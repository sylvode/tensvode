//! Huawei Ascend NPU SoC profiles (`Ascend910A/B1/B2/B3/B4/C`, `Ascend310P`),
//! device capability descriptors, and zero-SDK host CANN runtime probing.

use std::path::Path;
use tensvode_backend_device::{BackendKind, DeviceDescriptor};
use tensvode_core_dtype::DType;
use tensvode_core_types::{ByteSize, DeviceId};

/// Supported Huawei Ascend Da Vinci NPU SoC generations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AscendSocProfile {
    /// Ascend 910A: 32 GiB HBM2, 32 AI Cores.
    Ascend910A,
    /// Ascend 910B1: 64 GiB HBM2e, 24 AI Cores.
    Ascend910B1,
    /// Ascend 910B2: 64 GiB HBM2e, 24 AI Cores (Da Vinci V220).
    Ascend910B2,
    /// Ascend 910B3: 64 GiB HBM2e, 20 AI Cores.
    Ascend910B3,
    /// Ascend 910B4: 32 GiB HBM2e, 20 AI Cores.
    Ascend910B4,
    /// Ascend 910C: 128 GiB HBM3, 48 AI Cores, FP8 & W4A8 native support.
    Ascend910C,
    /// Ascend 310P: 24 GiB LPDDR4X/HBM, 8 AI Cores.
    Ascend310P,
}

impl AscendSocProfile {
    /// Parses an `aclrtGetSocName()` string into the closest `AscendSocProfile`.
    #[must_use]
    pub fn from_soc_name(name: &str) -> Self {
        let lower = name.trim().to_ascii_lowercase();
        if lower.contains("910c") {
            Self::Ascend910C
        } else if lower.contains("910b1") {
            Self::Ascend910B1
        } else if lower.contains("910b2") {
            Self::Ascend910B2
        } else if lower.contains("910b3") {
            Self::Ascend910B3
        } else if lower.contains("910b4") {
            Self::Ascend910B4
        } else if lower.contains("910b") {
            Self::Ascend910B2
        } else if lower.contains("310p") {
            Self::Ascend310P
        } else if lower.contains("910a") || lower.contains("910pro") || lower.contains("910") {
            Self::Ascend910A
        } else {
            Self::Ascend910B2
        }
    }

    #[must_use]
    pub const fn arch_tag(self) -> &'static str {
        match self {
            Self::Ascend910A => "ascend910a",
            Self::Ascend910B1 => "ascend910b1",
            Self::Ascend910B2 => "ascend910b2",
            Self::Ascend910B3 => "ascend910b3",
            Self::Ascend910B4 => "ascend910b4",
            Self::Ascend910C => "ascend910c",
            Self::Ascend310P => "ascend310p",
        }
    }

    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Ascend910A => "Huawei Ascend 910A",
            Self::Ascend910B1 => "Huawei Ascend 910B1",
            Self::Ascend910B2 => "Huawei Ascend 910B2 (Da Vinci V220)",
            Self::Ascend910B3 => "Huawei Ascend 910B3",
            Self::Ascend910B4 => "Huawei Ascend 910B4",
            Self::Ascend910C => "Huawei Ascend 910C",
            Self::Ascend310P => "Huawei Ascend 310P",
        }
    }

    #[must_use]
    pub const fn default_hbm_gib(self) -> usize {
        match self {
            Self::Ascend910A | Self::Ascend910B4 => 32,
            Self::Ascend910B1 | Self::Ascend910B2 | Self::Ascend910B3 => 64,
            Self::Ascend910C => 128,
            Self::Ascend310P => 24,
        }
    }

    #[must_use]
    pub const fn ai_cores(self) -> u32 {
        match self {
            Self::Ascend910A => 32,
            Self::Ascend910B1 | Self::Ascend910B2 => 24,
            Self::Ascend910B3 | Self::Ascend910B4 => 20,
            Self::Ascend910C => 48,
            Self::Ascend310P => 8,
        }
    }

    /// Da Vinci Cube fractal matrix tile edge (`16x16`).
    #[must_use]
    pub const fn cube_tile(self) -> u32 {
        16
    }

    /// Unified Buffer (UB) on-chip SRAM capacity per AI Core in KiB.
    #[must_use]
    pub const fn ub_sram_kib(self) -> u32 {
        match self {
            Self::Ascend910A | Self::Ascend310P => 256,
            Self::Ascend910B1
            | Self::Ascend910B2
            | Self::Ascend910B3
            | Self::Ascend910B4
            | Self::Ascend910C => 192,
        }
    }

    /// Peak HBM / device memory bandwidth in GB/s.
    #[must_use]
    pub const fn hbm_bandwidth_gbps(self) -> u32 {
        match self {
            Self::Ascend910A => 1200,
            Self::Ascend910B1 | Self::Ascend910B2 => 1600,
            Self::Ascend910B3 | Self::Ascend910B4 => 1200,
            Self::Ascend910C => 3200,
            Self::Ascend310P => 204,
        }
    }

    #[must_use]
    pub const fn supports_bf16(self) -> bool {
        matches!(
            self,
            Self::Ascend910B1
                | Self::Ascend910B2
                | Self::Ascend910B3
                | Self::Ascend910B4
                | Self::Ascend910C
        )
    }

    #[must_use]
    pub const fn supports_fp8(self) -> bool {
        matches!(self, Self::Ascend910C)
    }

    #[must_use]
    pub const fn supports_w4a8(self) -> bool {
        matches!(self, Self::Ascend910C)
    }
}

/// Complete hardware descriptor and microarchitectural parameters for a Huawei Ascend NPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CannDeviceProfile {
    pub descriptor: DeviceDescriptor,
    pub soc: AscendSocProfile,
    pub ai_cores: u32,
    pub cube_tile: u32,
    pub ub_sram_kib: u32,
    pub hbm_bandwidth_gbps: u32,
    pub supports_bf16: bool,
    pub supports_fp8: bool,
    pub supports_w4a8: bool,
}

impl CannDeviceProfile {
    /// Builds a `CannDeviceProfile` for the given device ordinal, SoC generation, and optional HBM override (GiB).
    #[must_use]
    pub fn for_soc(
        device_id: DeviceId,
        soc: AscendSocProfile,
        hbm_gib_override: Option<usize>,
    ) -> Self {
        let hbm_gib = hbm_gib_override
            .unwrap_or_else(|| soc.default_hbm_gib())
            .max(1);
        let mut supported_dtypes = vec![DType::FP32, DType::FP16, DType::INT8, DType::INT32];
        if soc.supports_bf16() {
            supported_dtypes.push(DType::BF16);
        }
        if soc.supports_fp8() {
            supported_dtypes.push(DType::FP8E4M3);
            supported_dtypes.push(DType::FP8E5M2);
        }

        let descriptor = DeviceDescriptor {
            id: device_id,
            generation: 1,
            kind: BackendKind::Cann,
            name: soc.display_name().to_string(),
            arch_tag: soc.arch_tag().to_string(),
            unified_memory: false,
            total_memory: ByteSize(hbm_gib.saturating_mul(1024 * 1024 * 1024)),
            warp_or_simd_width: 16,
            supported_dtypes,
        };

        Self {
            descriptor,
            soc,
            ai_cores: soc.ai_cores(),
            cube_tile: soc.cube_tile(),
            ub_sram_kib: soc.ub_sram_kib(),
            hbm_bandwidth_gbps: soc.hbm_bandwidth_gbps(),
            supports_bf16: soc.supports_bf16(),
            supports_fp8: soc.supports_fp8(),
            supports_w4a8: soc.supports_w4a8(),
        }
    }
}

/// Filesystem and environment probe result for a host CANN runtime installation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CannRuntimeProbe {
    pub acl_library_found: bool,
    pub davinci_device_present: bool,
    pub davinci_manager_present: bool,
    pub probed_acl_path: Option<String>,
}

impl CannRuntimeProbe {
    /// Returns `true` when both `libascendcl.so` (or override) and a Da Vinci kernel device node exist.
    #[must_use]
    pub const fn is_runtime_ready(&self) -> bool {
        self.acl_library_found && (self.davinci_device_present || self.davinci_manager_present)
    }
}

/// Zero-SDK filesystem probe for `TV_CANN_ACL_LIB`, `$ASCEND_TOOLKIT_HOME/lib64/libascendcl.so`,
/// `/usr/local/Ascend/ascend-toolkit/latest/lib64/libascendcl.so`, `/dev/davinci0`, and `/dev/davinci_manager`.
#[must_use]
pub fn probe_host_cann_runtime() -> CannRuntimeProbe {
    let mut candidates: Vec<String> = Vec::with_capacity(4);
    if let Ok(custom) = std::env::var("TV_CANN_ACL_LIB") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            candidates.push(trimmed.to_string());
        }
    }
    if let Ok(home) = std::env::var("ASCEND_TOOLKIT_HOME") {
        let trimmed = home.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            candidates.push(format!("{trimmed}/lib64/libascendcl.so"));
        }
    }
    candidates.push("/usr/local/Ascend/ascend-toolkit/latest/lib64/libascendcl.so".to_string());

    let mut probed_acl_path = None;
    for path in candidates {
        if Path::new(&path).exists() {
            probed_acl_path = Some(path);
            break;
        }
    }

    CannRuntimeProbe {
        acl_library_found: probed_acl_path.is_some(),
        davinci_device_present: Path::new("/dev/davinci0").exists(),
        davinci_manager_present: Path::new("/dev/davinci_manager").exists(),
        probed_acl_path,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soc_profiles_expose_accurate_architecture_and_dtype_matrix() {
        let p910a = CannDeviceProfile::for_soc(DeviceId(0), AscendSocProfile::Ascend910A, None);
        let p910b2 = CannDeviceProfile::for_soc(DeviceId(1), AscendSocProfile::Ascend910B2, None);
        let p910c = CannDeviceProfile::for_soc(DeviceId(2), AscendSocProfile::Ascend910C, None);
        let p310p = CannDeviceProfile::for_soc(DeviceId(3), AscendSocProfile::Ascend310P, None);

        assert_eq!(p910a.ai_cores, 32);
        assert!(!p910a.supports_bf16);
        assert!(!p910a.descriptor.supports_dtype(DType::BF16));

        assert_eq!(p910b2.descriptor.kind, BackendKind::Cann);
        assert_eq!(p910b2.descriptor.arch_tag, "ascend910b2");
        assert_eq!(p910b2.descriptor.warp_or_simd_width, 16);
        assert_eq!(p910b2.ai_cores, 24);
        assert_eq!(p910b2.ub_sram_kib, 192);
        assert!(p910b2.supports_bf16);
        assert!(!p910b2.supports_fp8);
        assert!(p910b2.descriptor.has_tensor_or_simd_matrix());

        assert_eq!(p910c.ai_cores, 48);
        assert_eq!(p910c.ub_sram_kib, 192);
        assert!(p910c.supports_bf16);
        assert!(p910c.supports_fp8);
        assert!(p910c.supports_w4a8);
        assert!(p910c.descriptor.supports_dtype(DType::FP8E4M3));

        assert_eq!(p310p.ai_cores, 8);
        assert_eq!(p310p.descriptor.arch_tag, "ascend310p");
    }

    #[test]
    fn parses_aclrt_soc_names_reliably() {
        assert_eq!(
            AscendSocProfile::from_soc_name("Ascend910B2"),
            AscendSocProfile::Ascend910B2
        );
        assert_eq!(
            AscendSocProfile::from_soc_name("Ascend910B3"),
            AscendSocProfile::Ascend910B3
        );
        assert_eq!(
            AscendSocProfile::from_soc_name("Ascend910C"),
            AscendSocProfile::Ascend910C
        );
        assert_eq!(
            AscendSocProfile::from_soc_name("Ascend310P3"),
            AscendSocProfile::Ascend310P
        );
        assert_eq!(
            AscendSocProfile::from_soc_name("Ascend910ProA"),
            AscendSocProfile::Ascend910A
        );
    }
}
