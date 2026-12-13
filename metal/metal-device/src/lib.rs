//! `tensvode-metal-device` — Apple Silicon (`Apple7..Apple10+`) unified-memory GPU topology,
//! SIMD-group matrix capabilities, OS/thermal fingerprint extraction, and VM page geometry.

pub mod apple_metal_ffi;

pub use apple_metal_ffi::{NativeMetalDevice, probe_native_metal_profile};

use tensvode_backend_device::{BackendKind, DeviceDescriptor};
use tensvode_core_dtype::DType;
use tensvode_core_types::{ByteSize, DeviceId};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AppleGpuFamily {
    Apple7M1,
    Apple8M2,
    Apple9M3,
    Apple9M4,
}

impl AppleGpuFamily {
    #[must_use]
    pub const fn supports_dynamic_caching(self) -> bool {
        matches!(self, Self::Apple9M3 | Self::Apple9M4)
    }
}

/// macOS / iOS `ProcessInfo.ThermalState` mirrored for thermal-aware tile & batch throttling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AppleThermalState {
    Nominal = 0,
    Fair = 1,
    Serious = 2,
    Critical = 3,
}

impl AppleThermalState {
    #[must_use]
    pub const fn max_batch_scale_numer_denom(self) -> (usize, usize) {
        match self {
            Self::Nominal | Self::Fair => (1, 1),
            Self::Serious => (1, 2),
            Self::Critical => (1, 4),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalDeviceProfile {
    pub descriptor: DeviceDescriptor,
    pub family: AppleGpuFamily,
    pub os_build_tag: String,
    pub thermal_state: AppleThermalState,
    pub vm_page_size_bytes: usize,
    pub recommended_max_working_set: ByteSize,
    pub max_buffer_length: ByteSize,
    pub has_simdgroup_matrix_fp16: bool,
    pub has_simdgroup_matrix_bf16: bool,
    pub max_threadgroup_memory_bytes: usize,
}

impl MetalDeviceProfile {
    #[must_use]
    pub fn simulated_apple_silicon(
        family: AppleGpuFamily,
        memory_gib: usize,
        os_build: &str,
    ) -> Self {
        let (chip_name, arch_tag, bf16) = match family {
            AppleGpuFamily::Apple7M1 => ("Apple M1 Unified GPU", "metal-apple7", false),
            AppleGpuFamily::Apple8M2 => ("Apple M2 Unified GPU", "metal-apple8", false),
            AppleGpuFamily::Apple9M3 => ("Apple M3 Unified GPU", "metal-apple9-m3", true),
            AppleGpuFamily::Apple9M4 => ("Apple M4 Unified GPU", "metal-apple9-m4", true),
        };
        let mut dtypes = vec![DType::FP32, DType::FP16, DType::INT8, DType::INT32];
        if bf16 {
            dtypes.push(DType::BF16);
        }
        let total_bytes = memory_gib.saturating_mul(1024 * 1024 * 1024);
        // Apple `recommendedMaxWorkingSetSize` typically allocates ~75% of unified DRAM to Metal
        let working_set = (total_bytes / 4) * 3;
        Self {
            descriptor: DeviceDescriptor {
                id: DeviceId(0),
                generation: 1,
                kind: BackendKind::Metal,
                name: chip_name.to_string(),
                arch_tag: arch_tag.to_string(),
                unified_memory: true,
                total_memory: ByteSize(total_bytes),
                warp_or_simd_width: 32,
                supported_dtypes: dtypes,
            },
            family,
            os_build_tag: os_build.to_string(),
            thermal_state: AppleThermalState::Nominal,
            vm_page_size_bytes: 16_384,
            recommended_max_working_set: ByteSize(working_set),
            max_buffer_length: ByteSize(total_bytes / 2),
            has_simdgroup_matrix_fp16: true,
            has_simdgroup_matrix_bf16: bf16,
            max_threadgroup_memory_bytes: 32 * 1024,
        }
    }

    #[must_use]
    pub fn calibration_fingerprint(&self) -> String {
        format!(
            "{}|{}|page={}|bf16={}",
            self.descriptor.arch_tag,
            self.os_build_tag,
            self.vm_page_size_bytes,
            u8::from(self.has_simdgroup_matrix_bf16)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apple_silicon_profiles_capture_bf16_working_set_and_thermal_scaling() {
        let m1 =
            MetalDeviceProfile::simulated_apple_silicon(AppleGpuFamily::Apple7M1, 16, "24C101");
        assert!(!m1.has_simdgroup_matrix_bf16);
        assert_eq!(m1.vm_page_size_bytes, 16_384);
        assert_eq!(
            m1.recommended_max_working_set,
            ByteSize(12 * 1024 * 1024 * 1024)
        );

        let m4 = MetalDeviceProfile::simulated_apple_silicon(AppleGpuFamily::Apple9M4, 32, "24D60");
        assert!(m4.has_simdgroup_matrix_bf16);
        assert!(m4.family.supports_dynamic_caching());
        assert_eq!(
            AppleThermalState::Critical.max_batch_scale_numer_denom(),
            (1, 4)
        );
    }
}
