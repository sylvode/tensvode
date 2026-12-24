//! AMD ROCm GPU/APU hardware identity classification, offset-safe `gcnArchName` discovery,
//! and truthful 8-stage `probe_rocm_host()` readiness reporting.

use std::path::Path;
use tensvode_backend_device::{
    BackendKind, CapabilityMaturityTier, DeviceDescriptor, DeviceReadinessStage,
    HardwareGateStatus, OrthogonalCapabilityAxes, detect_software_adapter,
};
use tensvode_core_dtype::DType;
use tensvode_core_error::CoreResult;
use tensvode_core_types::{ByteSize, DeviceId};

use crate::hip_ffi::{
    DynamicHipDriver, HIP_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY,
    HIP_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST, HIP_DEVICE_ATTRIBUTE_INTEGRATED,
    HIP_DEVICE_ATTRIBUTE_MANAGED_MEMORY, HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    HIP_DEVICE_ATTRIBUTE_PCI_BUS_ID, HIP_DEVICE_ATTRIBUTE_PCI_DEVICE_ID,
    HIP_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, HIP_DEVICE_ATTRIBUTE_WARP_SIZE,
    candidate_hip_library_paths,
};
use crate::hiprtc::{DynamicHipRtc, candidate_hiprtc_library_paths};

const GIB_U64: u64 = 1_u64 << 30;
const R9700_VRAM_THRESHOLD_BYTES: u64 = 24 * GIB_U64;

/// AMD discrete GPU and unified-memory APU ISA profile for ROCm / HIP dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RocmArchProfile {
    /// AMD RDNA 4 workstation GPU (`Radeon AI PRO R9700`, Wave32 WMMA, 32 GiB GDDR6).
    RadeonAiProR9700Gfx1201,
    /// AMD RDNA 4 discrete GPU (`Radeon RX 9070 XT / 9070`, Wave32 WMMA, 16 GiB GDDR6).
    Rdna4Gfx1201,
    /// AMD RDNA 3.5 unified-memory APU (`Ryzen AI Max+ 395 / Radeon 8060S`, 40 CU, Wave32 WMMA, UMA).
    StrixHaloGfx1151,
    /// AMD RDNA 3 discrete GPU (`Radeon RX 7900 XTX`, 24 GiB GDDR6, Wave32 WMMA).
    Rdna3Gfx1100,
    /// AMD CDNA 2 datacenter GPU (`Instinct MI250X / MI210`, HBM2e, Wave64 MFMA).
    Cdna2Gfx90a,
    /// AMD CDNA 3 datacenter GPU (`Instinct MI300X / MI325X`, 192-256 GiB HBM3, Wave64 FP8 MFMA).
    Cdna3Gfx942,
    /// AMD CDNA 4 datacenter GPU (`Instinct MI350X / MI355X`, 288 GiB HBM3e, Wave64 FP4/FP6/FP8 MFMA).
    Cdna4Gfx950,
    /// Unclassified `gfx*` target or unprobed driverless host.
    UnknownGfx,
}

/// Canonical alias exposing `AmdRocmArchProfile` alongside `RocmArchProfile`.
pub type AmdRocmArchProfile = RocmArchProfile;

#[allow(non_upper_case_globals)]
impl RocmArchProfile {
    /// Explicit SKU alias for `Instinct MI300X / MI325X` (`gfx942`).
    pub const Cdna3Mi300xGfx942: Self = Self::Cdna3Gfx942;
    /// Explicit SKU alias for `Instinct MI350X / MI355X` (`gfx950`).
    pub const Cdna4Mi355xGfx950: Self = Self::Cdna4Gfx950;
    /// Backwards-compatible alias for unprobed / unknown architecture state.
    pub const Unprobed: Self = Self::UnknownGfx;

    #[must_use]
    pub const fn wavefront_width(self) -> u32 {
        match self {
            Self::Cdna2Gfx90a | Self::Cdna3Gfx942 | Self::Cdna4Gfx950 => 64,
            Self::RadeonAiProR9700Gfx1201
            | Self::Rdna4Gfx1201
            | Self::StrixHaloGfx1151
            | Self::Rdna3Gfx1100 => 32,
            Self::UnknownGfx => 0,
        }
    }

    #[must_use]
    pub const fn supports_fp8_mfma(self) -> bool {
        matches!(self, Self::Cdna3Gfx942 | Self::Cdna4Gfx950)
    }

    #[must_use]
    pub const fn supports_fp8_wmma(self) -> bool {
        matches!(self, Self::RadeonAiProR9700Gfx1201 | Self::Rdna4Gfx1201)
    }

    #[must_use]
    pub const fn supports_native_fp4_fp6_mfma(self) -> bool {
        matches!(self, Self::Cdna4Gfx950)
    }

    #[must_use]
    pub const fn supports_wmma(self) -> bool {
        matches!(
            self,
            Self::RadeonAiProR9700Gfx1201
                | Self::Rdna4Gfx1201
                | Self::StrixHaloGfx1151
                | Self::Rdna3Gfx1100
        )
    }

    #[must_use]
    pub const fn supports_mfma(self) -> bool {
        matches!(
            self,
            Self::Cdna2Gfx90a | Self::Cdna3Gfx942 | Self::Cdna4Gfx950
        )
    }

    #[must_use]
    pub const fn is_unified_memory_apu(self) -> bool {
        matches!(self, Self::StrixHaloGfx1151)
    }

    #[must_use]
    pub const fn supports_zen5_avx512_synergy(self) -> bool {
        matches!(self, Self::StrixHaloGfx1151)
    }

    #[must_use]
    pub const fn compute_unit_count(self) -> u32 {
        match self {
            Self::RadeonAiProR9700Gfx1201 | Self::Rdna4Gfx1201 => 64,
            Self::StrixHaloGfx1151 => 40,
            Self::Rdna3Gfx1100 => 96,
            Self::Cdna2Gfx90a => 110,
            Self::Cdna3Gfx942 => 304,
            Self::Cdna4Gfx950 => 256,
            Self::UnknownGfx => 0,
        }
    }

    #[must_use]
    pub const fn default_vram_gib(self) -> usize {
        match self {
            Self::RadeonAiProR9700Gfx1201 => 32,
            Self::Rdna4Gfx1201 => 16,
            Self::StrixHaloGfx1151 => 96,
            Self::Rdna3Gfx1100 => 24,
            Self::Cdna2Gfx90a => 64,
            Self::Cdna3Gfx942 => 192,
            Self::Cdna4Gfx950 => 288,
            Self::UnknownGfx => 0,
        }
    }

    #[must_use]
    pub const fn max_unified_system_memory_gib(self) -> Option<usize> {
        match self {
            Self::StrixHaloGfx1151 => Some(128),
            _ => None,
        }
    }

    #[must_use]
    pub const fn peak_bandwidth_gb_s(self) -> u32 {
        match self {
            Self::RadeonAiProR9700Gfx1201 | Self::Rdna4Gfx1201 => 640,
            Self::StrixHaloGfx1151 => 256,
            Self::Rdna3Gfx1100 => 960,
            Self::Cdna2Gfx90a => 3200,
            Self::Cdna3Gfx942 => 5300,
            Self::Cdna4Gfx950 => 8000,
            Self::UnknownGfx => 0,
        }
    }

    #[must_use]
    pub const fn arch_tag(self) -> &'static str {
        match self {
            Self::RadeonAiProR9700Gfx1201 | Self::Rdna4Gfx1201 => "gfx1201",
            Self::StrixHaloGfx1151 => "gfx1151",
            Self::Rdna3Gfx1100 => "gfx1100",
            Self::Cdna2Gfx90a => "gfx90a",
            Self::Cdna3Gfx942 => "gfx942",
            Self::Cdna4Gfx950 => "gfx950",
            Self::UnknownGfx => "hip-reserved",
        }
    }

    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::RadeonAiProR9700Gfx1201 => "AMD Radeon AI PRO R9700 (RDNA 4 gfx1201 32GB)",
            Self::Rdna4Gfx1201 => "AMD Radeon RX 9070 XT (RDNA 4 gfx1201 16GB)",
            Self::StrixHaloGfx1151 => "AMD Ryzen AI Max+ 395 / Radeon 8060S (Strix Halo gfx1151)",
            Self::Rdna3Gfx1100 => "AMD Radeon RX 7900 XTX (RDNA 3 gfx1100)",
            Self::Cdna2Gfx90a => "AMD Instinct MI250X (CDNA 2 gfx90a)",
            Self::Cdna3Gfx942 => "AMD Instinct MI300X / MI325X (CDNA 3 gfx942)",
            Self::Cdna4Gfx950 => "AMD Instinct MI350X / MI355X (CDNA 4 gfx950)",
            Self::UnknownGfx => "AMD ROCm HIP Unclassified Backend",
        }
    }

    #[must_use]
    pub fn supported_dtypes(self) -> Vec<DType> {
        match self {
            Self::RadeonAiProR9700Gfx1201
            | Self::Rdna4Gfx1201
            | Self::Cdna3Gfx942
            | Self::Cdna4Gfx950 => vec![
                DType::FP32,
                DType::FP16,
                DType::BF16,
                DType::FP8E4M3,
                DType::FP8E5M2,
                DType::INT8,
                DType::INT32,
            ],
            Self::StrixHaloGfx1151 | Self::Rdna3Gfx1100 | Self::Cdna2Gfx90a => vec![
                DType::FP32,
                DType::FP16,
                DType::BF16,
                DType::INT8,
                DType::INT32,
            ],
            Self::UnknownGfx => Vec::new(),
        }
    }

    /// Classifies an AMD ROCm device from its reported marketing/ISA name AND live VRAM size,
    /// distinguishing 32 GiB `Radeon AI PRO R9700` (`gfx1201`) from 16 GiB `RX 9070 XT` (`gfx1201`).
    #[must_use]
    pub fn from_device_name_and_vram(name: &str, total_vram_bytes: Option<u64>) -> Self {
        let lower = name.to_ascii_lowercase();
        let is_r9700_name = lower.contains("r9700") || lower.contains("ai pro r9700");
        let is_9070_name = lower.contains("9070");
        let is_gfx1201 = lower.contains("gfx1201");

        if is_r9700_name {
            return Self::RadeonAiProR9700Gfx1201;
        }
        if is_gfx1201 || is_9070_name {
            if !is_9070_name && total_vram_bytes.is_some_and(|b| b >= R9700_VRAM_THRESHOLD_BYTES) {
                return Self::RadeonAiProR9700Gfx1201;
            }
            return Self::Rdna4Gfx1201;
        }
        if lower.contains("gfx1151")
            || lower.contains("8060s")
            || lower.contains("strix halo")
            || lower.contains("ai max")
            || lower.contains("max+ 395")
        {
            Self::StrixHaloGfx1151
        } else if lower.contains("gfx1100") || lower.contains("7900") {
            Self::Rdna3Gfx1100
        } else if lower.contains("gfx950") || lower.contains("mi350") || lower.contains("mi355") {
            Self::Cdna4Gfx950
        } else if lower.contains("gfx942") || lower.contains("mi300") || lower.contains("mi325") {
            Self::Cdna3Gfx942
        } else if lower.contains("gfx90a") || lower.contains("mi250") || lower.contains("mi210") {
            Self::Cdna2Gfx90a
        } else {
            Self::UnknownGfx
        }
    }

    /// Backwards-compatible name-only classification wrapper.
    #[must_use]
    pub fn from_device_name(name: &str) -> Self {
        Self::from_device_name_and_vram(name, None)
    }

    #[must_use]
    pub fn build_descriptor(
        self,
        id: DeviceId,
        name_override: Option<String>,
        vram_bytes_override: Option<usize>,
    ) -> DeviceDescriptor {
        let total_bytes = vram_bytes_override
            .unwrap_or_else(|| self.default_vram_gib().saturating_mul(1_usize << 30));
        DeviceDescriptor {
            id,
            generation: 1,
            kind: BackendKind::Rocm,
            name: name_override.unwrap_or_else(|| self.canonical_name().to_string()),
            arch_tag: self.arch_tag().to_string(),
            unified_memory: self.is_unified_memory_apu(),
            total_memory: ByteSize(total_bytes),
            warp_or_simd_width: self.wavefront_width(),
            supported_dtypes: self.supported_dtypes(),
        }
    }
}

/// Extracts a valid `gfx<hex>[features]` token from an arbitrary string or raw property buffer.
#[must_use]
pub fn extract_gfx_arch_token(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut i = 0;
    while i + 6 <= bytes.len() {
        if &bytes[i..i + 3] == b"gfx" && bytes[i + 3].is_ascii_hexdigit() {
            let mut end = i + 3;
            let mut hex_digits = 0_usize;
            while end < bytes.len() && bytes[end].is_ascii_hexdigit() {
                hex_digits += 1;
                end += 1;
            }
            if (3..=5).contains(&hex_digits) {
                while end < bytes.len()
                    && (bytes[end].is_ascii_alphanumeric()
                        || matches!(bytes[end], b':' | b'+' | b'-' | b'_'))
                {
                    end += 1;
                }
                return Some(lower[i..end].to_string());
            }
        }
        i += 1;
    }
    None
}

/// Strips target feature suffixes (e.g. `gfx942:sramecc+:xnack-` -> `gfx942`) for `--gpu-architecture=`.
#[must_use]
pub fn canonical_gfx_arch_tag(gcn_arch_name: &str) -> String {
    gcn_arch_name
        .split(':')
        .next()
        .unwrap_or(gcn_arch_name)
        .trim()
        .to_ascii_lowercase()
}

/// Scans a 4096-byte raw `hipDeviceProp_t` buffer for NUL-terminated `gfx*` `gcnArchName` strings
/// without assuming fragile ROCm 5 vs ROCm 6 struct offsets (`name[256]` is at offset 0, while
/// `gcnArchName[256]` sits after numeric fields).
#[must_use]
pub fn scan_raw_hip_device_prop_for_gcn_arch(raw: &[u8; 4096]) -> Option<String> {
    // Scan post-`name[256]` region first so `gcnArchName` (which includes `:sramecc`/`:xnack`) wins.
    for slice in [&raw[256..], &raw[..256]] {
        for nul_seg in slice.split(|&b| b == 0) {
            if nul_seg.len() >= 6
                && nul_seg.len() <= 128
                && nul_seg.iter().all(|&c| (0x20..=0x7e).contains(&c))
                && let Ok(s) = core::str::from_utf8(nul_seg)
                && s.trim_start().to_ascii_lowercase().starts_with("gfx")
                && let Some(tok) = extract_gfx_arch_token(s)
            {
                return Some(tok);
            }
        }
    }
    None
}

/// Converts Linux KFD `gfx_target_version` decimal integer (e.g. `90402` -> `gfx942`,
/// `120001` -> `gfx1201`, `110501` -> `gfx1151`, `90010` -> `gfx90a`) into a `gfx` tag.
#[must_use]
pub fn kfd_gfx_target_version_to_arch(ver: u64) -> Option<String> {
    if ver == 0 {
        return None;
    }
    let major = ver / 10_000;
    let minor = (ver / 100) % 100;
    let step = ver % 100;
    if !(9..=20).contains(&major) {
        return None;
    }
    Some(format!("gfx{major}{minor:x}{step:x}"))
}

fn probe_kfd_sysfs_gfx_arch(ordinal: u16) -> Option<String> {
    let nodes_dir = Path::new("/sys/class/kfd/kfd/nodes");
    let entries = std::fs::read_dir(nodes_dir).ok()?;
    let mut gpu_arches = Vec::new();
    let mut node_paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
    node_paths.sort();
    for node_path in node_paths {
        let props = std::fs::read_to_string(node_path.join("properties")).ok()?;
        let mut gfx_ver = 0_u64;
        for line in props.lines() {
            let mut parts = line.split_whitespace();
            if parts.next() == Some("gfx_target_version")
                && let Some(v_str) = parts.next()
                && let Ok(v) = v_str.parse::<u64>()
            {
                gfx_ver = v;
            }
        }
        if let Some(tag) = kfd_gfx_target_version_to_arch(gfx_ver) {
            gpu_arches.push(tag);
        }
    }
    gpu_arches.into_iter().nth(usize::from(ordinal))
}

/// Verified per-device hardware identity and memory snapshot returned by [`probe_rocm_host`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmDeviceProbeInfo {
    pub ordinal: u16,
    pub name: String,
    pub gcn_arch_name: String,
    pub arch_tag: String,
    pub arch_profile: AmdRocmArchProfile,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub wavefront_size: u32,
    pub compute_units: u32,
    pub pci_bus_id: Option<String>,
    pub pci_domain: Option<i32>,
    pub pci_bus: Option<i32>,
    pub pci_device: Option<i32>,
    pub device_uuid_hex: Option<String>,
    pub is_integrated_apu: bool,
    pub can_map_host_memory: bool,
    pub managed_memory_supported: bool,
    pub direct_managed_mem_access_from_host: bool,
    pub readiness_stage: DeviceReadinessStage,
    pub is_simulated: bool,
    pub software_adapter_marker: Option<&'static str>,
}

/// Host-wide ROCm / HIP & HIPRTC readiness report strictly enforcing the 8-stage readiness ladder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmHostProbeReport {
    pub readiness_stage: DeviceReadinessStage,
    pub is_simulated: bool,
    pub kfd_device_present: bool,
    pub render_node_present: bool,
    pub hip_lib_discovered_path: Option<String>,
    pub hip_lib_loaded_path: Option<String>,
    pub hiprtc_lib_discovered_path: Option<String>,
    pub hiprtc_lib_loaded_path: Option<String>,
    pub driver_version: Option<i32>,
    pub runtime_version: Option<i32>,
    pub hiprtc_version: Option<(i32, i32)>,
    pub devices: Vec<RocmDeviceProbeInfo>,
    pub diagnostic: String,
}

impl RocmHostProbeReport {
    #[must_use]
    pub const fn maturity_tier(&self) -> CapabilityMaturityTier {
        self.readiness_stage
            .to_maturity_tier(true, self.is_simulated)
    }

    #[must_use]
    pub const fn capability_axes(&self) -> OrthogonalCapabilityAxes {
        self.readiness_stage
            .to_capability_axes(true, self.is_simulated)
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
}

/// Queries live HIP device identity and VRAM on `ordinal`, failing closed if `hipMemGetInfo` fails.
#[cfg(unix)]
pub fn probe_single_hip_device(
    driver: &DynamicHipDriver,
    ordinal: u16,
    hiprtc_ready: bool,
) -> CoreResult<RocmDeviceProbeInfo> {
    driver.validate_ordinal(ordinal)?;
    driver.set_device(ordinal)?;
    let name = driver.device_name(ordinal)?;
    // Fail-closed: never swallow `hipMemGetInfo` failure into a fabricated default VRAM profile.
    let (free_vram_bytes, total_vram_bytes) = driver.mem_info(ordinal)?;

    let prop_gcn = driver
        .raw_device_properties_4k(ordinal)
        .ok()
        .and_then(|raw| scan_raw_hip_device_prop_for_gcn_arch(&raw));
    let name_gcn = extract_gfx_arch_token(&name);
    let kfd_gcn = probe_kfd_sysfs_gfx_arch(ordinal);

    let combined_hint = match (&prop_gcn, &kfd_gcn) {
        (Some(g), _) => format!("{name} ({g})"),
        (None, Some(k)) => format!("{name} ({k})"),
        (None, None) => name.clone(),
    };
    let arch_profile =
        AmdRocmArchProfile::from_device_name_and_vram(&combined_hint, Some(total_vram_bytes));

    let gcn_arch_name = prop_gcn
        .or(name_gcn)
        .or(kfd_gcn)
        .unwrap_or_else(|| arch_profile.arch_tag().to_string());
    let arch_tag = {
        let base = canonical_gfx_arch_tag(&gcn_arch_name);
        if base.starts_with("gfx") {
            base
        } else {
            arch_profile.arch_tag().to_string()
        }
    };

    let queried_warp = driver
        .device_attribute(ordinal, HIP_DEVICE_ATTRIBUTE_WARP_SIZE)
        .ok()
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&w| w == 32 || w == 64);
    let wavefront_size = queried_warp.unwrap_or_else(|| arch_profile.wavefront_width());

    let compute_units = driver
        .device_attribute(ordinal, HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .ok()
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&c| c > 0)
        .unwrap_or_else(|| arch_profile.compute_unit_count());

    let is_integrated_apu = driver
        .device_attribute(ordinal, HIP_DEVICE_ATTRIBUTE_INTEGRATED)
        .map(|v| v != 0)
        .unwrap_or_else(|_| arch_profile.is_unified_memory_apu());
    let can_map_host_memory = driver
        .device_attribute(ordinal, HIP_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY)
        .map(|v| v != 0)
        .unwrap_or(is_integrated_apu);
    let managed_memory_supported = driver
        .device_attribute(ordinal, HIP_DEVICE_ATTRIBUTE_MANAGED_MEMORY)
        .map(|v| v != 0)
        .unwrap_or(false);
    let direct_managed_mem_access_from_host = driver
        .device_attribute(
            ordinal,
            HIP_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST,
        )
        .map(|v| v != 0)
        .unwrap_or(false);

    let pci_bus_id = driver.device_pci_bus_id(ordinal).ok();
    let pci_domain = driver
        .device_attribute(ordinal, HIP_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID)
        .ok();
    let pci_bus = driver
        .device_attribute(ordinal, HIP_DEVICE_ATTRIBUTE_PCI_BUS_ID)
        .ok();
    let pci_device = driver
        .device_attribute(ordinal, HIP_DEVICE_ATTRIBUTE_PCI_DEVICE_ID)
        .ok();
    let device_uuid_hex = driver.device_uuid_hex(ordinal).ok();

    let software_adapter_marker = detect_software_adapter(&name);
    let is_simulated = driver.is_mock_driver() || software_adapter_marker.is_some();

    let module_ok = hiprtc_ready
        && driver.has_module_launch_api()
        && driver.has_event_api()
        && arch_tag.starts_with("gfx")
        && (wavefront_size == 32 || wavefront_size == 64);
    let readiness_stage = if module_ok {
        DeviceReadinessStage::ModuleCompatible
    } else {
        DeviceReadinessStage::DeviceVisible
    };

    Ok(RocmDeviceProbeInfo {
        ordinal,
        name,
        gcn_arch_name,
        arch_tag,
        arch_profile,
        total_vram_bytes,
        free_vram_bytes,
        wavefront_size,
        compute_units,
        pci_bus_id,
        pci_domain,
        pci_bus,
        pci_device,
        device_uuid_hex,
        is_integrated_apu,
        can_map_host_memory,
        managed_memory_supported,
        direct_managed_mem_access_from_host,
        readiness_stage,
        is_simulated,
        software_adapter_marker,
    })
}

/// Probes the current host for ROCm runtime/compiler libraries and live AMD GPU/APU devices.
///
/// Strictly separates `Unavailable -> LibraryDiscovered -> LibraryLoaded -> DeviceVisible ->
/// ModuleCompatible` and NEVER claims `SelfTestPassed`, `CorrectnessVerified`, or `HardwareMeasured`
/// from filesystem presence or device enumeration alone.
#[must_use]
pub fn probe_rocm_host() -> RocmHostProbeReport {
    let kfd_device_present = Path::new("/dev/kfd").exists();
    let render_node_present = Path::new("/dev/dri/renderD128").exists();

    let (hip_cands, hip_explicit) = candidate_hip_library_paths();
    let hip_lib_discovered_path = hip_cands
        .iter()
        .find(|p| p.exists())
        .and_then(|p| p.to_str().map(ToOwned::to_owned));

    let (rtc_cands, _) = candidate_hiprtc_library_paths();
    let hiprtc_lib_discovered_path = rtc_cands
        .iter()
        .find(|p| p.exists())
        .and_then(|p| p.to_str().map(ToOwned::to_owned));

    #[cfg(not(unix))]
    {
        let _ = hip_explicit;
        return RocmHostProbeReport {
            readiness_stage: DeviceReadinessStage::Unavailable,
            is_simulated: false,
            kfd_device_present,
            render_node_present,
            hip_lib_discovered_path,
            hip_lib_loaded_path: None,
            hiprtc_lib_discovered_path,
            hiprtc_lib_loaded_path: None,
            driver_version: None,
            runtime_version: None,
            hiprtc_version: None,
            devices: Vec::new(),
            diagnostic: "dynamic ROCm HIP runtime requires a Unix host".to_string(),
        };
    }

    #[cfg(unix)]
    {
        if hip_explicit && hip_lib_discovered_path.is_none() {
            return RocmHostProbeReport {
                readiness_stage: DeviceReadinessStage::Unavailable,
                is_simulated: false,
                kfd_device_present,
                render_node_present,
                hip_lib_discovered_path: None,
                hip_lib_loaded_path: None,
                hiprtc_lib_discovered_path,
                hiprtc_lib_loaded_path: None,
                driver_version: None,
                runtime_version: None,
                hiprtc_version: None,
                devices: Vec::new(),
                diagnostic: "explicit TV_ROCM_HIP_LIB override path does not exist".to_string(),
            };
        }

        let drv = match DynamicHipDriver::open_system_or_env() {
            Ok(d) => d,
            Err(e) => {
                let stage = if hip_lib_discovered_path.is_some() {
                    DeviceReadinessStage::LibraryDiscovered
                } else {
                    DeviceReadinessStage::Unavailable
                };
                return RocmHostProbeReport {
                    readiness_stage: stage,
                    is_simulated: false,
                    kfd_device_present,
                    render_node_present,
                    hip_lib_discovered_path,
                    hip_lib_loaded_path: None,
                    hiprtc_lib_discovered_path,
                    hiprtc_lib_loaded_path: None,
                    driver_version: None,
                    runtime_version: None,
                    hiprtc_version: None,
                    devices: Vec::new(),
                    diagnostic: format!("HIP runtime dlopen failed: {e}"),
                };
            }
        };

        let mut is_simulated = drv.is_mock_driver();
        let hip_lib_loaded_path = Some(drv.loaded_path().to_string());
        let driver_version = drv.driver_version().ok();
        let runtime_version = drv.runtime_version().ok();

        let (hiprtc_lib_loaded_path, hiprtc_version, hiprtc_ready) =
            match DynamicHipRtc::open_system_or_env() {
                Ok(rtc) => {
                    is_simulated |= rtc.is_mock_hiprtc();
                    (
                        Some(rtc.loaded_path().to_string()),
                        Some(rtc.version()),
                        true,
                    )
                }
                Err(_) => (None, None, false),
            };

        let count = match drv.device_count() {
            Ok(c) => c,
            Err(e) => {
                return RocmHostProbeReport {
                    readiness_stage: DeviceReadinessStage::LibraryLoaded,
                    is_simulated,
                    kfd_device_present,
                    render_node_present,
                    hip_lib_discovered_path,
                    hip_lib_loaded_path,
                    hiprtc_lib_discovered_path,
                    hiprtc_lib_loaded_path,
                    driver_version,
                    runtime_version,
                    hiprtc_version,
                    devices: Vec::new(),
                    diagnostic: format!("HIP library loaded but hipGetDeviceCount failed: {e}"),
                };
            }
        };

        if count == 0 {
            return RocmHostProbeReport {
                readiness_stage: DeviceReadinessStage::LibraryLoaded,
                is_simulated,
                kfd_device_present,
                render_node_present,
                hip_lib_discovered_path,
                hip_lib_loaded_path,
                hiprtc_lib_discovered_path,
                hiprtc_lib_loaded_path,
                driver_version,
                runtime_version,
                hiprtc_version,
                devices: Vec::new(),
                diagnostic: "HIP library loaded cleanly, 0 AMD GPU devices visible".to_string(),
            };
        }

        let mut devices = Vec::new();
        let mut last_err = None;
        for ord in 0..count {
            let Ok(ord_u16) = u16::try_from(ord) else {
                break;
            };
            match probe_single_hip_device(&drv, ord_u16, hiprtc_ready) {
                Ok(info) => {
                    is_simulated |= info.is_simulated;
                    devices.push(info);
                }
                Err(e) => {
                    last_err = Some(e.to_string());
                }
            }
        }

        if devices.is_empty() {
            return RocmHostProbeReport {
                readiness_stage: DeviceReadinessStage::LibraryLoaded,
                is_simulated,
                kfd_device_present,
                render_node_present,
                hip_lib_discovered_path,
                hip_lib_loaded_path,
                hiprtc_lib_discovered_path,
                hiprtc_lib_loaded_path,
                driver_version,
                runtime_version,
                hiprtc_version,
                devices,
                diagnostic: last_err
                    .unwrap_or_else(|| "all visible HIP devices failed property/VRAM probe".into()),
            };
        }

        if is_simulated {
            for d in &mut devices {
                d.is_simulated = true;
            }
        }

        let max_dev_stage = devices
            .iter()
            .map(|d| d.readiness_stage)
            .max()
            .unwrap_or(DeviceReadinessStage::LibraryLoaded);
        let diagnostic = format!(
            "probed {} HIP device(s); max_stage={}, simulated={}",
            devices.len(),
            max_dev_stage.as_str(),
            is_simulated
        );

        RocmHostProbeReport {
            readiness_stage: max_dev_stage,
            is_simulated,
            kfd_device_present,
            render_node_present,
            hip_lib_discovered_path,
            hip_lib_loaded_path,
            hiprtc_lib_discovered_path,
            hiprtc_lib_loaded_path,
            driver_version,
            runtime_version,
            hiprtc_version,
            devices,
            diagnostic,
        }
    }
}

/// Legacy lightweight filesystem/env ROCm probe snapshot preserved for existing callers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmRuntimeProbe {
    pub hip_lib_found: bool,
    pub kfd_device_present: bool,
    pub env_override_path: Option<String>,
}

impl RocmRuntimeProbe {
    #[must_use]
    pub const fn is_runtime_ready(&self) -> bool {
        self.hip_lib_found && (self.kfd_device_present || self.env_override_path.is_some())
    }
}

/// Probes host filesystem and environment for an AMD ROCm / HIP runtime without panicking.
#[must_use]
pub fn probe_host_rocm_runtime() -> RocmRuntimeProbe {
    let env_override_path = std::env::var("TV_ROCM_HIP_LIB")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let (cands, explicit) = candidate_hip_library_paths();
    let hip_lib_found = if explicit {
        cands.first().is_some_and(|p| p.exists())
    } else {
        cands.iter().any(|p| p.exists())
    };
    let kfd_device_present = Path::new("/dev/kfd").exists();

    RocmRuntimeProbe {
        hip_lib_found,
        kfd_device_present,
        env_override_path,
    }
}
