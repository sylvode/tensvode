//! Four-axis quantized kernel capability registry (`Q22`).
//!
//! Enforces strict separation between genuine hardware-native quantized kernels, lower-tier
//! fallbacks, scalar reference math, and host simulation. Rejects host-simulated kernels and
//! scalar-only dtype matches masquerading as hardware acceleration with
//! [`QuantErrorCode::KernelUnsupported`] (exit 60).

use std::collections::BTreeSet;
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{FormatRegistry, OpId, builtin_format_registry};

use crate::{BackendKind, CapabilityMaturityTier, DeviceDescriptor};

/// Execution phase axis for quantized kernel selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QuantPhase {
    Prefill,
    Decode,
    TrainingForward,
    TrainingBackward,
    Calibration,
    Repack,
}

/// Underlying arithmetic execution path actually performed by a registered kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QuantMathKind {
    /// Hardware tensor-core / matrix-core / AMX / XMX / Ascend Cube quantized MMA.
    NativeTensorCore,
    /// Native CPU SIMD (`NEON`/`AVX2`/`AVX-512`) or GPU warp/wavefront ALU micro-kernel.
    NativeSimd,
    /// Subgroup / shared-memory cooperative ALU decode + FMA (e.g. Vulkan SPIR-V / WGSL).
    NativeSubgroupAlu,
    /// On-device dequantization to FP16/BF16 followed by dense hardware MMA.
    DequantToFp16,
    /// On-device dequantization to FP32 followed by dense execution.
    DequantToFp32,
    /// Pure scalar reference path (never eligible as native hardware acceleration).
    ScalarReference,
    /// Host-side emulation / CI simulation (never eligible for native hardware dispatch).
    HostSimulation,
}

impl QuantMathKind {
    /// Returns `true` for genuinely hardware-accelerated execution paths.
    #[must_use]
    pub const fn is_hardware_native(self) -> bool {
        matches!(
            self,
            Self::NativeTensorCore
                | Self::NativeSimd
                | Self::NativeSubgroupAlu
                | Self::DequantToFp16
        )
    }

    /// Returns `true` if this path is scalar-only or host-simulated.
    #[must_use]
    pub const fn is_scalar_or_simulated(self) -> bool {
        matches!(self, Self::ScalarReference | Self::HostSimulation)
    }

    /// Numeric preference rank (higher is higher-grade native execution).
    #[must_use]
    pub const fn preference_rank(self) -> u8 {
        match self {
            Self::NativeTensorCore => 6,
            Self::NativeSimd => 5,
            Self::NativeSubgroupAlu => 4,
            Self::DequantToFp16 => 3,
            Self::DequantToFp32 => 2,
            Self::ScalarReference => 1,
            Self::HostSimulation => 0,
        }
    }
}

/// Kernel grade tier used to pick the highest-grade native kernel deterministically.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QuantKernelTier {
    /// Highest-grade target-tuned native hardware kernel (e.g. Cube/MFMA/XMX/tcgen05/simdgroup).
    Tier0HardwareNative,
    /// Vendor runtime library kernel (e.g. `aclnn`, `rocBLAS`, `cuBLASLt`, `oneDNN`).
    Tier1VendorLibrary,
    /// Portable GPU shader kernel (e.g. Vulkan SPIR-V / WebGPU WGSL).
    Tier2GenericShader,
    /// Vectorized CPU SIMD micro-kernel (`AVX-512` / `AVX2` / `NEON`).
    Tier3CpuSimd,
    /// Scalar fallback kernel (only allowed on CPU when explicitly permitted).
    Tier4ScalarFallback,
}

impl QuantKernelTier {
    /// Numeric priority rank (higher is preferred).
    #[must_use]
    pub const fn priority_rank(self) -> u8 {
        match self {
            Self::Tier0HardwareNative => 5,
            Self::Tier1VendorLibrary => 4,
            Self::Tier2GenericShader => 3,
            Self::Tier3CpuSimd => 2,
            Self::Tier4ScalarFallback => 1,
        }
    }
}

/// Fallback policy controlling whether lower-tier or scalar kernels may be selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FallbackPolicy {
    /// Require an exact hardware-native match; deny any scalar or dequant-only fallback.
    Deny,
    /// Allow any non-simulated native or on-device dequant tier, still rejecting scalar/host-sim.
    AllowLowerNativeTier,
    /// Allow CPU scalar reference fallback ONLY on `BackendKind::Cpu` (never host-sim).
    AllowCpuScalarReference,
}

/// Four-axis quantized kernel registration entry (`phase`, `arch_tag`, `format_id`, `group_size`,
/// `accum_dtype`, `actual_math`, `tier`, `supports_device_event`, `is_host_simulation`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantKernelRegistration {
    pub kernel_id: String,
    pub backend: BackendKind,
    pub op: OpId,
    pub phase: QuantPhase,
    pub arch_tag: String,
    pub format_id: String,
    pub group_size: u32,
    pub accum_dtype: DType,
    pub actual_math: QuantMathKind,
    pub tier: QuantKernelTier,
    pub supports_device_event: bool,
    pub is_host_simulation: bool,
    pub maturity: CapabilityMaturityTier,
}

impl QuantKernelRegistration {
    /// Returns `true` if this entry represents a host-simulated kernel.
    #[must_use]
    pub const fn is_simulated(&self) -> bool {
        self.is_host_simulation || matches!(self.actual_math, QuantMathKind::HostSimulation)
    }

    /// Returns `true` if this entry attempts to claim accelerator hardware execution via scalar math.
    #[must_use]
    pub fn is_scalar_masquerade(&self) -> bool {
        if self.actual_math == QuantMathKind::ScalarReference {
            return self.backend != BackendKind::Cpu
                || matches!(
                    self.tier,
                    QuantKernelTier::Tier0HardwareNative
                        | QuantKernelTier::Tier1VendorLibrary
                        | QuantKernelTier::Tier2GenericShader
                        | QuantKernelTier::Tier3CpuSimd
                );
        }
        false
    }
}

/// Query describing the required quantized kernel contract for dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantKernelQuery {
    pub backend: BackendKind,
    pub op: OpId,
    pub phase: QuantPhase,
    pub arch_tag: String,
    pub format_id: String,
    pub group_size: u32,
    pub accum_dtype: DType,
    pub require_device_event: bool,
    pub require_hardware_native: bool,
    pub fallback_policy: FallbackPolicy,
}

/// Per-candidate audit trail entry explaining why each registration was accepted or rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantKernelAuditEntry {
    pub kernel_id: String,
    pub backend: BackendKind,
    pub tier: QuantKernelTier,
    pub actual_math: QuantMathKind,
    pub accepted: bool,
    pub reason: String,
}

/// Deterministic 4-axis quantized kernel registry (`Q22`).
#[derive(Clone, Debug)]
pub struct QuantKernelRegistry {
    formats: FormatRegistry,
    entries: Vec<QuantKernelRegistration>,
    seen_ids: BTreeSet<String>,
}

impl Default for QuantKernelRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl QuantKernelRegistry {
    /// Creates an empty registry backed by the canonical built-in [`FormatRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            formats: builtin_format_registry(),
            entries: Vec::new(),
            seen_ids: BTreeSet::new(),
        }
    }

    /// Registers a quantized kernel entry after validating format existence and ID uniqueness.
    pub fn register(&mut self, reg: QuantKernelRegistration) -> CoreResult<()> {
        if reg.kernel_id.trim().is_empty() || reg.arch_tag.trim().is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantKernelRegistry::register",
                "kernel_id and arch_tag must be non-empty",
            ));
        }
        if reg.group_size == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantKernelRegistry::register",
                format!("kernel `{}` has invalid group_size=0", reg.kernel_id),
            ));
        }
        // FormatKey must exist in the canonical format registry.
        let _ = self.formats.resolve(&reg.format_id)?;
        if !self.seen_ids.insert(reg.kernel_id.clone()) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantKernelRegistry::register",
                format!("duplicate QuantKernelRegistration `{}`", reg.kernel_id),
            ));
        }
        self.entries.push(reg);
        Ok(())
    }

    /// Returns the number of registered kernels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no kernels are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Selects the highest-grade qualified native kernel matching `query` deterministically.
    ///
    /// Strictly rejects host-simulated entries, unverified maturity entries, scalar-only
    /// masquerades, and formats lacking `device_executable` capability with
    /// [`QuantErrorCode::KernelUnsupported`] (exit 60).
    pub fn select(
        &self,
        query: &QuantKernelQuery,
    ) -> CoreResult<(&QuantKernelRegistration, Vec<QuantKernelAuditEntry>)> {
        let fmt_desc = self.formats.resolve(&query.format_id)?;
        let mut audit = Vec::with_capacity(self.entries.len());
        let mut best: Option<((u8, u8, u8, u8), usize)> = None;

        for (idx, reg) in self.entries.iter().enumerate() {
            if reg.backend != query.backend {
                audit.push(reject_entry(reg, "backend mismatch"));
                continue;
            }
            if reg.op != query.op {
                audit.push(reject_entry(reg, "operator OpId mismatch"));
                continue;
            }
            if reg.phase != query.phase {
                audit.push(reject_entry(reg, "execution phase mismatch"));
                continue;
            }
            if reg.arch_tag != query.arch_tag {
                audit.push(reject_entry(reg, "architecture tag mismatch"));
                continue;
            }
            if reg.format_id != query.format_id {
                audit.push(reject_entry(reg, "quant format_id mismatch"));
                continue;
            }
            if reg.group_size != query.group_size {
                audit.push(reject_entry(reg, "group_size mismatch"));
                continue;
            }
            if reg.accum_dtype != query.accum_dtype {
                audit.push(reject_entry(reg, "accumulator dtype mismatch"));
                continue;
            }
            if reg.is_simulated() {
                audit.push(reject_entry(
                    reg,
                    "rejected: host simulation kernel cannot satisfy hardware dispatch",
                ));
                continue;
            }
            if reg.is_scalar_masquerade() {
                audit.push(reject_entry(
                    reg,
                    "rejected: scalar-only math masquerading as native hardware kernel",
                ));
                continue;
            }
            if !matches!(
                reg.maturity,
                CapabilityMaturityTier::CorrectnessVerified
                    | CapabilityMaturityTier::HardwareMeasured
            ) {
                audit.push(reject_entry(
                    reg,
                    "rejected: kernel maturity below CorrectnessVerified",
                ));
                continue;
            }
            if query.require_device_event && !reg.supports_device_event {
                audit.push(reject_entry(
                    reg,
                    "rejected: missing real hardware device event receipt support",
                ));
                continue;
            }
            if (query.require_hardware_native || query.backend != BackendKind::Cpu)
                && !fmt_desc.geometry.capabilities.device_executable
            {
                audit.push(reject_entry(
                    reg,
                    "rejected: format lacks device_executable capability bit",
                ));
                continue;
            }

            let tier_allowed = match query.fallback_policy {
                FallbackPolicy::Deny => {
                    if query.require_hardware_native {
                        reg.actual_math.is_hardware_native()
                    } else {
                        !reg.actual_math.is_scalar_or_simulated()
                    }
                }
                FallbackPolicy::AllowLowerNativeTier => !reg.actual_math.is_scalar_or_simulated(),
                FallbackPolicy::AllowCpuScalarReference => {
                    if reg.actual_math == QuantMathKind::ScalarReference {
                        query.backend == BackendKind::Cpu && !query.require_hardware_native
                    } else {
                        !reg.is_simulated()
                    }
                }
            };
            if !tier_allowed {
                audit.push(reject_entry(
                    reg,
                    "rejected: kernel grade forbidden by fallback policy or hardware-native requirement",
                ));
                continue;
            }

            audit.push(QuantKernelAuditEntry {
                kernel_id: reg.kernel_id.clone(),
                backend: reg.backend,
                tier: reg.tier,
                actual_math: reg.actual_math,
                accepted: true,
                reason: "qualified".to_string(),
            });

            let maturity_rank = match reg.maturity {
                CapabilityMaturityTier::HardwareMeasured => 2,
                CapabilityMaturityTier::CorrectnessVerified => 1,
                CapabilityMaturityTier::Compilable | CapabilityMaturityTier::Placeholder => 0,
            };
            let rank = (
                reg.tier.priority_rank(),
                reg.actual_math.preference_rank(),
                maturity_rank,
                u8::from(reg.supports_device_event),
            );
            let should_replace = match best {
                None => true,
                Some((best_rank, best_idx)) => {
                    rank > best_rank
                        || (rank == best_rank && reg.kernel_id < self.entries[best_idx].kernel_id)
                }
            };
            if should_replace {
                best = Some((rank, idx));
            }
        }

        if let Some((_, winner_idx)) = best {
            Ok((&self.entries[winner_idx], audit))
        } else {
            Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "QuantKernelRegistry::select",
                format!(
                    "no qualified native kernel for backend={:?} op={} phase={:?} arch=`{}` format=`{}` group={} accum={:?} (evaluated {} registrations)",
                    query.backend,
                    query.op.as_str(),
                    query.phase,
                    query.arch_tag,
                    query.format_id,
                    query.group_size,
                    query.accum_dtype,
                    audit.len()
                ),
            ))
        }
    }

    /// Validates that a `DeviceDescriptor` claiming scalar dtype support does NOT bypass
    /// 4-axis quantized kernel registration (`Q22`).
    pub fn resolve_for_device(
        &self,
        device: &DeviceDescriptor,
        query: &QuantKernelQuery,
    ) -> CoreResult<(&QuantKernelRegistration, Vec<QuantKernelAuditEntry>)> {
        if device.kind != query.backend || device.arch_tag != query.arch_tag {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "QuantKernelRegistry::resolve_for_device",
                format!(
                    "device ({:?}, `{}`) does not match query ({:?}, `{}`)",
                    device.kind, device.arch_tag, query.backend, query.arch_tag
                ),
            ));
        }
        match self.select(query) {
            Ok(found) => Ok(found),
            Err(_) if device.supports_dtype(query.accum_dtype) => Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "QuantKernelRegistry::resolve_for_device",
                format!(
                    "scalar dtype {:?} match on device `{}` cannot masquerade as quantized hardware kernel `{}`",
                    query.accum_dtype, device.name, query.format_id
                ),
            )),
            Err(err) => Err(err),
        }
    }
}

fn reject_entry(reg: &QuantKernelRegistration, reason: &str) -> QuantKernelAuditEntry {
    QuantKernelAuditEntry {
        kernel_id: reg.kernel_id.clone(),
        backend: reg.backend,
        tier: reg.tier,
        actual_math: reg.actual_math,
        accepted: false,
        reason: reason.to_string(),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_types::{ByteSize, DeviceId};

    fn sample_reg(
        id: &str,
        tier: QuantKernelTier,
        math: QuantMathKind,
        sim: bool,
        event: bool,
    ) -> QuantKernelRegistration {
        QuantKernelRegistration {
            kernel_id: id.to_string(),
            backend: BackendKind::Rocm,
            op: OpId::LinearGemvV1,
            phase: QuantPhase::Decode,
            arch_tag: "gfx942".to_string(),
            format_id: "tv.sym_int4_v1".to_string(),
            group_size: 32,
            accum_dtype: DType::FP32,
            actual_math: math,
            tier,
            supports_device_event: event,
            is_host_simulation: sim,
            maturity: CapabilityMaturityTier::HardwareMeasured,
        }
    }

    #[test]
    fn t_q22_pos_selects_highest_grade_native_kernel_and_audits_candidates() {
        let mut reg = QuantKernelRegistry::new();
        reg.register(sample_reg(
            "rocm.dequant_fp16",
            QuantKernelTier::Tier2GenericShader,
            QuantMathKind::DequantToFp16,
            false,
            true,
        ))
        .unwrap();
        reg.register(sample_reg(
            "rocm.mfma_native",
            QuantKernelTier::Tier0HardwareNative,
            QuantMathKind::NativeTensorCore,
            false,
            true,
        ))
        .unwrap();
        reg.register(sample_reg(
            "rocm.host_sim",
            QuantKernelTier::Tier0HardwareNative,
            QuantMathKind::NativeTensorCore,
            true,
            true,
        ))
        .unwrap();

        let query = QuantKernelQuery {
            backend: BackendKind::Rocm,
            op: OpId::LinearGemvV1,
            phase: QuantPhase::Decode,
            arch_tag: "gfx942".to_string(),
            format_id: "tv.sym_int4_v1".to_string(),
            group_size: 32,
            accum_dtype: DType::FP32,
            require_device_event: true,
            require_hardware_native: true,
            fallback_policy: FallbackPolicy::Deny,
        };

        let (winner, audit) = reg.select(&query).unwrap();
        assert_eq!(winner.kernel_id, "rocm.mfma_native");
        assert_eq!(audit.len(), 3);
        assert!(
            audit
                .iter()
                .any(|a| a.kernel_id == "rocm.host_sim" && !a.accepted)
        );
    }

    #[test]
    fn t_q22_neg_rejects_host_simulation_and_scalar_dtype_masquerade() {
        let mut reg = QuantKernelRegistry::new();
        reg.register(sample_reg(
            "rocm.sim_only",
            QuantKernelTier::Tier0HardwareNative,
            QuantMathKind::NativeTensorCore,
            true,
            true,
        ))
        .unwrap();
        reg.register(sample_reg(
            "rocm.scalar_masquerade",
            QuantKernelTier::Tier0HardwareNative,
            QuantMathKind::ScalarReference,
            false,
            true,
        ))
        .unwrap();

        let query = QuantKernelQuery {
            backend: BackendKind::Rocm,
            op: OpId::LinearGemvV1,
            phase: QuantPhase::Decode,
            arch_tag: "gfx942".to_string(),
            format_id: "tv.sym_int4_v1".to_string(),
            group_size: 32,
            accum_dtype: DType::FP32,
            require_device_event: true,
            require_hardware_native: true,
            fallback_policy: FallbackPolicy::Deny,
        };

        let err = reg.select(&query).unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
        assert_eq!(err.cli_exit_code(), 60);

        // Device claiming scalar FP32 support MUST NOT masquerade as hardware quantized support.
        let dev = DeviceDescriptor {
            id: DeviceId(0),
            generation: 1,
            kind: BackendKind::Rocm,
            name: "AMD MI300X".to_string(),
            arch_tag: "gfx942".to_string(),
            unified_memory: false,
            total_memory: ByteSize(192 * 1024 * 1024 * 1024),
            warp_or_simd_width: 64,
            supported_dtypes: vec![DType::FP32, DType::FP16],
        };
        let masq_err = reg.resolve_for_device(&dev, &query).unwrap_err();
        assert_eq!(
            masq_err.quant_code(),
            Some(QuantErrorCode::KernelUnsupported)
        );
        assert_eq!(masq_err.cli_exit_code(), 60);
    }
}
