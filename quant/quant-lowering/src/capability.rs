//! Backend capability snapshots, execution tier hierarchy, Apple ANE attribution guards,
//! simulated-adapter detection, and deterministic `KernelKey` selection (`Q22`, `Q25`, `Q59`, §9.1).

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::fmt;
use tensvode_backend_device::BackendKind;
use tensvode_quant_core::{CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode};
use tensvode_quant_ir::{validate_no_host_path, validate_non_empty_id};

/// Domain tag for canonical `KernelKey` SHA-256 digests (`TVQ1:kernel_key`).
pub const KERNEL_KEY_DOMAIN: &str = "kernel_key";

/// Hardware and accelerator provider taxonomy across all eight base backends plus Apple ANE (§9.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ProviderKind {
    Cpu,
    Metal,
    Cuda,
    Rocm,
    Vulkan,
    WebGpu,
    IntelLevelZero,
    AscendCann,
    AppleNeuralRegion,
}

impl ProviderKind {
    /// Canonical stable wire identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Cuda => "cuda",
            Self::Rocm => "rocm",
            Self::Vulkan => "vulkan",
            Self::WebGpu => "webgpu",
            Self::IntelLevelZero => "intel_level_zero",
            Self::AscendCann => "ascend_cann",
            Self::AppleNeuralRegion => "apple_neural_region",
        }
    }

    /// Maps a base [`BackendKind`] from `tensvode-backend-device` to a [`ProviderKind`].
    #[must_use]
    pub const fn from_backend_kind(kind: BackendKind) -> Self {
        match kind {
            BackendKind::Cpu => Self::Cpu,
            BackendKind::Metal => Self::Metal,
            BackendKind::Cuda => Self::Cuda,
            BackendKind::Rocm => Self::Rocm,
            BackendKind::Vulkan => Self::Vulkan,
            BackendKind::Wgpu => Self::WebGpu,
            BackendKind::IntelXpu => Self::IntelLevelZero,
            BackendKind::Cann => Self::AscendCann,
        }
    }

    /// Returns `true` for non-CPU accelerator providers (GPU / NPU / ANE).
    #[must_use]
    pub const fn is_hardware_accelerator(self) -> bool {
        !matches!(self, Self::Cpu)
    }

    /// Returns `true` for providers that may execute over unified memory (`uma*`).
    #[must_use]
    pub const fn supports_uma_domain(self) -> bool {
        matches!(
            self,
            Self::Cpu | Self::Metal | Self::AppleNeuralRegion | Self::Vulkan | Self::WebGpu
        )
    }

    /// Encodes the provider tag deterministically into a `TVQ1:` byte stream.
    pub fn canonical_encode(self, enc: &mut CanonicalEncoder) {
        let tag = match self {
            Self::Cpu => 0_u8,
            Self::Metal => 1_u8,
            Self::Cuda => 2_u8,
            Self::Rocm => 3_u8,
            Self::Vulkan => 4_u8,
            Self::WebGpu => 5_u8,
            Self::IntelLevelZero => 6_u8,
            Self::AscendCann => 7_u8,
            Self::AppleNeuralRegion => 8_u8,
        };
        enc.write_u8(tag);
    }
}

impl fmt::Display for ProviderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Execution tier ordered highest-to-lowest priority for kernel selection (§9.1).
///
/// - `Fused`: register-level unpack + MAC inside the device kernel.
/// - `DeviceTile`: bounded device-side tile staging buffer accounted in `MemoryTimelineLedger`.
/// - `HostReference`: pure host scalar reference; legal only on `Cpu` or `FallbackPolicy::AllowHost`.
/// - `Unsupported`: ineligible for lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ExecutionTier {
    Fused,
    DeviceTile,
    HostReference,
    Unsupported,
}

impl ExecutionTier {
    /// Numeric priority score where higher values indicate strictly higher selection preference.
    #[must_use]
    pub const fn priority_score(self) -> u8 {
        match self {
            Self::Fused => 3,
            Self::DeviceTile => 2,
            Self::HostReference => 1,
            Self::Unsupported => 0,
        }
    }

    /// Canonical wire string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fused => "fused",
            Self::DeviceTile => "device_tile",
            Self::HostReference => "host_reference",
            Self::Unsupported => "unsupported",
        }
    }

    /// Encodes the tier deterministically into a `TVQ1:` byte stream.
    pub fn canonical_encode(self, enc: &mut CanonicalEncoder) {
        let tag = match self {
            Self::Fused => 0_u8,
            Self::DeviceTile => 1_u8,
            Self::HostReference => 2_u8,
            Self::Unsupported => 3_u8,
        };
        enc.write_u8(tag);
    }
}

impl fmt::Display for ExecutionTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Placement attribution evidence for `ProviderKind::AppleNeuralRegion` (`Q59`, `Q60`, §9.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AneAttributionKind {
    /// Verified hardware placement proof on the Apple Neural Engine.
    ConfirmedAne,
    /// Public framework executed the region without hardware placement attribution proof.
    FrameworkUnattributed,
    /// Framework silently fell back away from ANE to GPU/CPU.
    NonAneFallback,
}

impl AneAttributionKind {
    /// Canonical wire string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConfirmedAne => "confirmed_ane",
            Self::FrameworkUnattributed => "framework_unattributed",
            Self::NonAneFallback => "non_ane_fallback",
        }
    }

    /// Selection priority score for ANE attribution quality.
    #[must_use]
    pub const fn priority_score(self) -> u8 {
        match self {
            Self::ConfirmedAne => 3,
            Self::FrameworkUnattributed => 2,
            Self::NonAneFallback => 1,
        }
    }

    /// Encodes the attribution tag deterministically into a `TVQ1:` byte stream.
    pub fn canonical_encode(self, enc: &mut CanonicalEncoder) {
        let tag = match self {
            Self::ConfirmedAne => 0_u8,
            Self::FrameworkUnattributed => 1_u8,
            Self::NonAneFallback => 2_u8,
        };
        enc.write_u8(tag);
    }
}

impl fmt::Display for AneAttributionKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Execution phase for phase-specialized kernel binding (`Q25`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum KernelPhase {
    Prefill,
    Decode,
    Verify,
}

impl KernelPhase {
    /// Canonical wire string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Verify => "verify",
        }
    }

    /// Encodes the phase deterministically into a `TVQ1:` byte stream.
    pub fn canonical_encode(self, enc: &mut CanonicalEncoder) {
        let tag = match self {
            Self::Prefill => 0_u8,
            Self::Decode => 1_u8,
            Self::Verify => 2_u8,
        };
        enc.write_u8(tag);
    }
}

impl fmt::Display for KernelPhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Explicit fallback policy controlling non-fused and cross-device kernel selection (`Q25`, §9.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FallbackPolicy {
    /// Require native `ExecutionTier::Fused` on the target hardware provider (fail closed otherwise).
    Deny,
    /// Permit `ExecutionTier::DeviceTile` bounded staging kernels in addition to `Fused`.
    AllowDeviceTile,
    /// Permit `ExecutionTier::HostReference` fallback (and simulated/CPU fallback) explicitly.
    AllowHost,
}

impl FallbackPolicy {
    /// Canonical wire string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Deny => "deny",
            Self::AllowDeviceTile => "allow_device_tile",
            Self::AllowHost => "allow_host",
        }
    }
}

impl fmt::Display for FallbackPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Fully qualified quantized kernel capability descriptor (`Q22`, `Q25`, §9.1).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelKey {
    pub kernel_id: String,
    pub provider: ProviderKind,
    pub phase: KernelPhase,
    pub arch_tag: String,
    pub format_id: String,
    pub group_size: u32,
    pub accum_dtype: String,
    pub actual_math: String,
    pub tier: ExecutionTier,
    pub tile_workspace_bytes: u64,
    pub supports_device_event: bool,
    pub ane_attribution: Option<AneAttributionKind>,
}

impl KernelKey {
    /// Validates kernel metadata hygiene, positive `group_size`, and host-path isolation.
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("KernelKey.kernel_id", &self.kernel_id)?;
        validate_no_host_path("KernelKey.kernel_id", &self.kernel_id)?;
        validate_non_empty_id("KernelKey.arch_tag", &self.arch_tag)?;
        validate_no_host_path("KernelKey.arch_tag", &self.arch_tag)?;
        validate_non_empty_id("KernelKey.format_id", &self.format_id)?;
        validate_no_host_path("KernelKey.format_id", &self.format_id)?;
        validate_non_empty_id("KernelKey.accum_dtype", &self.accum_dtype)?;
        validate_no_host_path("KernelKey.accum_dtype", &self.accum_dtype)?;
        validate_non_empty_id("KernelKey.actual_math", &self.actual_math)?;
        validate_no_host_path("KernelKey.actual_math", &self.actual_math)?;
        if self.group_size == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "KernelKey::validate",
                format!("kernel `{}` must declare group_size >= 1", self.kernel_id),
            ));
        }
        Ok(())
    }

    /// Encodes all semantic fields deterministically into a `TVQ1:` byte stream.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.kernel_id);
        self.provider.canonical_encode(enc);
        self.phase.canonical_encode(enc);
        enc.write_str(&self.arch_tag);
        enc.write_str(&self.format_id);
        enc.write_u32(self.group_size);
        enc.write_str(&self.accum_dtype);
        enc.write_str(&self.actual_math);
        self.tier.canonical_encode(enc);
        enc.write_u64(self.tile_workspace_bytes);
        enc.write_bool(self.supports_device_event);
        match self.ane_attribution {
            None => enc.write_u8(0),
            Some(kind) => {
                enc.write_u8(1);
                kind.canonical_encode(enc);
            }
        }
    }

    /// Computes the canonical `TVQ1:kernel_key` SHA-256 digest.
    #[must_use]
    pub fn digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        self.canonical_encode(&mut enc);
        enc.finish_domain(KERNEL_KEY_DOMAIN)
    }
}

/// Point-in-time hardware capability snapshot bound to a target device fingerprint (`Q22`, `Q25`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantCapabilitySnapshot {
    pub device_fingerprint: String,
    pub provider: ProviderKind,
    pub arch_tag: String,
    pub driver_version: String,
    pub kernels: Vec<KernelKey>,
    pub alignment_bytes: u64,
    /// Explicitly marks software rasterizers or host simulators (`SwiftShader`, `llvmpipe`,
    /// `host-sim`) so they can never be misreported as native hardware.
    pub is_simulated_adapter: bool,
}

impl QuantCapabilitySnapshot {
    /// Validates fingerprint, architecture, driver hygiene, power-of-two alignment, and kernels.
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id(
            "QuantCapabilitySnapshot.device_fingerprint",
            &self.device_fingerprint,
        )?;
        validate_no_host_path(
            "QuantCapabilitySnapshot.device_fingerprint",
            &self.device_fingerprint,
        )?;
        validate_non_empty_id("QuantCapabilitySnapshot.arch_tag", &self.arch_tag)?;
        validate_no_host_path("QuantCapabilitySnapshot.arch_tag", &self.arch_tag)?;
        validate_non_empty_id(
            "QuantCapabilitySnapshot.driver_version",
            &self.driver_version,
        )?;
        validate_no_host_path(
            "QuantCapabilitySnapshot.driver_version",
            &self.driver_version,
        )?;
        if !self.alignment_bytes.is_power_of_two() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantCapabilitySnapshot::validate",
                format!(
                    "alignment_bytes {} must be a non-zero power of two",
                    self.alignment_bytes
                ),
            ));
        }
        for kernel in &self.kernels {
            kernel.validate()?;
        }
        Ok(())
    }

    /// Returns `true` if `is_simulated_adapter` is set OR if device fingerprint, driver version,
    /// or arch tag identifies a software rasterizer / simulator (`SwiftShader`, `llvmpipe`, etc.).
    #[must_use]
    pub fn is_effectively_simulated(&self) -> bool {
        self.is_simulated_adapter
            || is_simulated_adapter_string(&self.device_fingerprint)
            || is_simulated_adapter_string(&self.driver_version)
            || is_simulated_adapter_string(&self.arch_tag)
    }

    /// Returns `true` only when this snapshot is eligible to back native hardware execution claims.
    #[must_use]
    pub fn is_native_hardware_claim_allowed(&self) -> bool {
        !self.is_effectively_simulated()
    }
}

/// Detects software rasterizer or host-simulation adapter markers (case-insensitive).
#[must_use]
pub fn is_simulated_adapter_string(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    const MARKERS: [&str; 8] = [
        "swiftshader",
        "llvmpipe",
        "lavapipe",
        "softpipe",
        "host-sim",
        "host_sim",
        "software_rasterizer",
        "software rasterizer",
    ];
    MARKERS.iter().any(|marker| lower.contains(marker))
}

/// Selects the highest-priority eligible kernel matching `(phase, format_id, group_size)`.
///
/// Enforcement rules (`Q22`, `Q25`, `Q31`, `Q59`, §9.1):
/// - Rejects software/simulated adapters (`SwiftShader`, `llvmpipe`, `host-sim`) on hardware
///   providers unless `fallback == FallbackPolicy::AllowHost` (`KernelUnsupported`, exit 60).
/// - Rejects `ExecutionTier::HostReference` masquerading as hardware unless
///   `snapshot.provider == ProviderKind::Cpu || fallback == FallbackPolicy::AllowHost` (exit 60).
/// - Rejects `ExecutionTier::DeviceTile` under `FallbackPolicy::Deny` (exit 60).
/// - Rejects `ProviderKind::AppleNeuralRegion` (or any kernel) without
///   `Some(AneAttributionKind::ConfirmedAne)` when `require_attributed_ane` is `true` (exit 60).
/// - Breaks ties deterministically (independent of `snapshot.kernels` order).
pub fn select_best_kernel<'a>(
    snapshot: &'a QuantCapabilitySnapshot,
    phase: KernelPhase,
    format_id: &str,
    group_size: u32,
    fallback: FallbackPolicy,
    require_attributed_ane: bool,
) -> CoreResult<&'a KernelKey> {
    snapshot.validate()?;
    validate_non_empty_id("select_best_kernel.format_id", format_id)?;
    validate_no_host_path("select_best_kernel.format_id", format_id)?;
    if group_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "select_best_kernel",
            "group_size must be >= 1",
        ));
    }

    if snapshot.provider.is_hardware_accelerator()
        && snapshot.is_effectively_simulated()
        && fallback != FallbackPolicy::AllowHost
    {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "select_best_kernel",
            format!(
                "simulated adapter `{}` ({} / {}) cannot be selected as native hardware under fallback={fallback}",
                snapshot.device_fingerprint, snapshot.provider, snapshot.driver_version
            ),
        ));
    }

    let mut best: Option<&'a KernelKey> = None;
    let mut rejection_reason: Option<String> = None;

    for kernel in &snapshot.kernels {
        if kernel.phase != phase || kernel.format_id != format_id || kernel.group_size != group_size
        {
            continue;
        }
        if kernel.tier == ExecutionTier::Unsupported {
            record_reason(
                &mut rejection_reason,
                format!("kernel `{}` is marked Unsupported", kernel.kernel_id),
            );
            continue;
        }

        // Provider and architecture matching.
        let is_native_provider = kernel.provider == snapshot.provider;
        let is_host_fallback_provider =
            kernel.provider == ProviderKind::Cpu && fallback == FallbackPolicy::AllowHost;
        if !is_native_provider && !is_host_fallback_provider {
            continue;
        }
        if is_native_provider
            && kernel.arch_tag != snapshot.arch_tag
            && kernel.arch_tag != "generic"
            && kernel.arch_tag != "any"
        {
            record_reason(
                &mut rejection_reason,
                format!(
                    "kernel `{}` targets arch `{}` != device arch `{}`",
                    kernel.kernel_id, kernel.arch_tag, snapshot.arch_tag
                ),
            );
            continue;
        }

        // Reject HostReference masquerading as hardware unless provider == Cpu or AllowHost.
        if kernel.tier == ExecutionTier::HostReference
            && snapshot.provider != ProviderKind::Cpu
            && fallback != FallbackPolicy::AllowHost
        {
            record_reason(
                &mut rejection_reason,
                format!(
                    "kernel `{}` is HostReference masquerading on {} (requires provider==Cpu or fallback=allow_host)",
                    kernel.kernel_id, snapshot.provider
                ),
            );
            continue;
        }

        // Reject DeviceTile under FallbackPolicy::Deny.
        if kernel.tier == ExecutionTier::DeviceTile && fallback == FallbackPolicy::Deny {
            record_reason(
                &mut rejection_reason,
                format!(
                    "kernel `{}` requires DeviceTile fallback, disallowed under fallback=deny",
                    kernel.kernel_id
                ),
            );
            continue;
        }

        // Apple Neural Engine attribution enforcement (Q59 / Q60).
        if require_attributed_ane {
            let confirmed = kernel.provider == ProviderKind::AppleNeuralRegion
                && kernel.ane_attribution == Some(AneAttributionKind::ConfirmedAne);
            if !confirmed {
                record_reason(
                    &mut rejection_reason,
                    format!(
                        "kernel `{}` lacks ConfirmedAne attribution (provider={}, attribution={:?})",
                        kernel.kernel_id, kernel.provider, kernel.ane_attribution
                    ),
                );
                continue;
            }
        } else if kernel.provider == ProviderKind::AppleNeuralRegion
            && kernel.ane_attribution == Some(AneAttributionKind::NonAneFallback)
            && fallback == FallbackPolicy::Deny
        {
            record_reason(
                &mut rejection_reason,
                format!(
                    "kernel `{}` reports NonAneFallback under fallback=deny",
                    kernel.kernel_id
                ),
            );
            continue;
        }

        match best {
            None => best = Some(kernel),
            Some(current) => {
                if compare_kernel_preference(kernel, current, snapshot) == Ordering::Greater {
                    best = Some(kernel);
                }
            }
        }
    }

    best.ok_or_else(|| {
        let extra = rejection_reason
            .map(|r| format!(" ({r})"))
            .unwrap_or_default();
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "select_best_kernel",
            format!(
                "no eligible kernel for provider={} arch=`{}` phase={phase} format=`{format_id}` group_size={group_size} fallback={fallback} require_attributed_ane={require_attributed_ane}{extra}",
                snapshot.provider, snapshot.arch_tag
            ),
        )
    })
}

fn record_reason(slot: &mut Option<String>, msg: String) {
    if slot.is_none() {
        *slot = Some(msg);
    }
}

fn compare_kernel_preference(
    lhs: &KernelKey,
    rhs: &KernelKey,
    snapshot: &QuantCapabilitySnapshot,
) -> Ordering {
    let key = |k: &KernelKey| {
        let ane_score = k
            .ane_attribution
            .map_or(0_u8, AneAttributionKind::priority_score);
        (
            k.tier.priority_score(),
            k.provider == snapshot.provider,
            ane_score,
            k.arch_tag == snapshot.arch_tag,
            k.supports_device_event,
        )
    };
    key(lhs)
        .cmp(&key(rhs))
        .then_with(|| rhs.tile_workspace_bytes.cmp(&lhs.tile_workspace_bytes))
        .then_with(|| rhs.kernel_id.cmp(&lhs.kernel_id))
}
