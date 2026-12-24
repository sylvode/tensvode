//! Unified hardware execution contract (`D01`): 8-stage readiness ladder, controlled bootstrap
//! self-test channel, explicit requested backend/ordinal/mode (`resident` / `streamed` / `hybrid`),
//! per-stage and per-window device provenance tracking, and anti-simulation guards.

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use crate::{BackendKind, CapabilityMaturityTier, HardwareGateStatus, OrthogonalCapabilityAxes};

/// Ordered 8-stage backend readiness ladder separating filesystem discovery from real hardware
/// execution and measured combination verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DeviceReadinessStage {
    /// No runtime library or device node discovered.
    Unavailable = 0,
    /// Dynamic runtime shared library path exists on disk (`dlopen` not yet verified).
    LibraryDiscovered = 1,
    /// Runtime shared library loaded via `dlopen` and mandatory C ABI symbols resolved.
    LibraryLoaded = 2,
    /// Target device ordinal enumerated with verified properties and real free/total memory query.
    DeviceVisible = 3,
    /// Target architecture (`gfx*` / `sm_*` / Metal family) matches a loadable kernel module/RTC.
    ModuleCompatible = 4,
    /// Minimal real device buffer + kernel launch + event sync + numeric parity self-test passed.
    SelfTestPassed = 5,
    /// Requested operator, dtype, geometry, and memory budget are verified schedulable.
    OpSchedulable = 6,
    /// Target `(model, backend, arch, quant, execution_mode)` combination measured on live hardware.
    CombinationMeasured = 7,
    /// Hardware-specific tuning/calibration cache validated for the current device and driver digest.
    Calibrated = 8,
}

impl DeviceReadinessStage {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unavailable => "unavailable",
            Self::LibraryDiscovered => "library_discovered",
            Self::LibraryLoaded => "library_loaded",
            Self::DeviceVisible => "device_visible",
            Self::ModuleCompatible => "module_compatible",
            Self::SelfTestPassed => "self_test_passed",
            Self::OpSchedulable => "op_schedulable",
            Self::CombinationMeasured => "combination_measured",
            Self::Calibrated => "calibrated",
        }
    }

    /// Maps a truthful readiness stage (and simulation flag) onto [`CapabilityMaturityTier`].
    ///
    /// Mere library discovery, `dlopen`, or device enumeration NEVER promotes a backend to
    /// `CorrectnessVerified` or `HardwareMeasured`, and simulated drivers are capped at
    /// `Compilable`.
    #[must_use]
    pub const fn to_maturity_tier(
        self,
        compile_feature_enabled: bool,
        is_simulated: bool,
    ) -> CapabilityMaturityTier {
        if !compile_feature_enabled {
            return CapabilityMaturityTier::Placeholder;
        }
        if is_simulated {
            return CapabilityMaturityTier::Compilable;
        }
        match self {
            Self::Unavailable
            | Self::LibraryDiscovered
            | Self::LibraryLoaded
            | Self::DeviceVisible
            | Self::ModuleCompatible => CapabilityMaturityTier::Compilable,
            Self::SelfTestPassed | Self::OpSchedulable => {
                CapabilityMaturityTier::CorrectnessVerified
            }
            Self::CombinationMeasured | Self::Calibrated => {
                CapabilityMaturityTier::HardwareMeasured
            }
        }
    }

    /// Builds truthful [`OrthogonalCapabilityAxes`] from the verified readiness stage.
    #[must_use]
    pub const fn to_capability_axes(
        self,
        compile_feature_enabled: bool,
        is_simulated: bool,
    ) -> OrthogonalCapabilityAxes {
        let runtime_driver_ready = !is_simulated && (self as u8) >= (Self::SelfTestPassed as u8);
        let calibration_cache_valid = !is_simulated && matches!(self, Self::Calibrated);
        OrthogonalCapabilityAxes {
            compile_feature_enabled,
            runtime_driver_ready,
            calibration_cache_valid,
            maturity_tier: self.to_maturity_tier(compile_feature_enabled, is_simulated),
        }
    }
}

/// Execution channel distinguishing controlled bootstrap self-tests from public operator/model
/// dispatch (preventing circular deadlocks on fresh devices while blocking unverified public dispatch).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecutionChannel {
    /// Internal bootstrap probe permitted once `ModuleCompatible` is reached in order to run the
    /// minimal device kernel + event parity check that promotes a handle to `SelfTestPassed`.
    ControlledSelfTest,
    /// Public operator, inference, benchmark, or serving dispatch; strictly requires `>= SelfTestPassed`.
    PublicDispatch,
}

impl ExecutionChannel {
    pub fn verify_stage_permitted(
        self,
        stage: DeviceReadinessStage,
        is_simulated: bool,
        allow_simulated_in_test: bool,
    ) -> CoreResult<()> {
        if is_simulated && !allow_simulated_in_test {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "ExecutionChannel::verify_stage_permitted",
                "simulated or mock driver handles are forbidden in strict hardware execution",
            ));
        }
        let min_stage = match self {
            Self::ControlledSelfTest => DeviceReadinessStage::ModuleCompatible,
            Self::PublicDispatch => DeviceReadinessStage::SelfTestPassed,
        };
        if stage < min_stage {
            return Err(CoreError::Unsupported(match self {
                Self::ControlledSelfTest => {
                    "device has not reached ModuleCompatible stage required for bootstrap self-test"
                }
                Self::PublicDispatch => {
                    "device has not passed runtime self-test required for public operator dispatch"
                }
            }));
        }
        Ok(())
    }
}

/// Explicit memory/compute placement contract requested via `--execution <resident|streamed|hybrid>`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DeviceExecutionMode {
    /// All active backbone weights and KV slots stay resident on the target accelerator; any layer
    /// or sliding-window CPU fallback fails closed.
    #[default]
    Resident,
    /// Explicit double-buffered layer/slab H2D DMA streaming for VRAM-constrained discrete GPUs
    /// (recording host pinned bytes, VRAM peak, H2D bytes, and DMA event counts; no silent CPU compute).
    Streamed,
    /// Explicit accelerator + CPU cooperative execution; per-stage actual devices are disclosed and
    /// never reported as `resident`.
    Hybrid,
}

impl DeviceExecutionMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Streamed => "streamed",
            Self::Hybrid => "hybrid",
        }
    }

    pub fn parse_strict(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "resident" => Ok(Self::Resident),
            "streamed" => Ok(Self::Streamed),
            "hybrid" => Ok(Self::Hybrid),
            _ => Err(CoreError::Config(
                "invalid --execution value; expected `resident`, `streamed`, or `hybrid`",
            )),
        }
    }
}

/// User-facing `--backend <auto|cpu|cuda|metal|cann|rocm>` selection policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BackendSelectionPolicy {
    /// Automatic deterministic discovery across compiled and verified backends.
    #[default]
    Auto,
    /// Explicit backend requirement; fails closed if unavailable (zero silent downgrade to CPU).
    Explicit(BackendKind),
}

impl BackendSelectionPolicy {
    #[must_use]
    pub const fn explicit_kind(self) -> Option<BackendKind> {
        match self {
            Self::Auto => None,
            Self::Explicit(k) => Some(k),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Explicit(k) => k.canonical_name(),
        }
    }

    pub fn parse_strict(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Explicit(BackendKind::Cpu)),
            "cuda" => Ok(Self::Explicit(BackendKind::Cuda)),
            "metal" => Ok(Self::Explicit(BackendKind::Metal)),
            "cann" => Ok(Self::Explicit(BackendKind::Cann)),
            "rocm" => Ok(Self::Explicit(BackendKind::Rocm)),
            "vulkan" => Ok(Self::Explicit(BackendKind::Vulkan)),
            "intel-xpu" | "intel_xpu" => Ok(Self::Explicit(BackendKind::IntelXpu)),
            "wgpu" => Ok(Self::Explicit(BackendKind::Wgpu)),
            _ => Err(CoreError::Config(
                "invalid --backend value; expected `auto`, `cpu`, `cuda`, `metal`, `cann`, or `rocm`",
            )),
        }
    }
}

/// Complete requested device & execution policy threaded from CLI/SDK into `EngineBuilder` and runtimes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RequestedExecutionConfig {
    pub backend: BackendSelectionPolicy,
    pub device_ordinal: u16,
    pub execution_mode: DeviceExecutionMode,
    pub execution_mode_explicit: bool,
}

impl Default for RequestedExecutionConfig {
    fn default() -> Self {
        Self {
            backend: BackendSelectionPolicy::Auto,
            device_ordinal: 0,
            execution_mode: DeviceExecutionMode::Resident,
            execution_mode_explicit: false,
        }
    }
}

impl RequestedExecutionConfig {
    #[must_use]
    pub const fn explicit(
        kind: BackendKind,
        device_ordinal: u16,
        execution_mode: DeviceExecutionMode,
    ) -> Self {
        Self {
            backend: BackendSelectionPolicy::Explicit(kind),
            device_ordinal,
            execution_mode,
            execution_mode_explicit: true,
        }
    }
}

/// Per-stage actual device placement record (`backbone`, `kv_cache`, `moe_experts`, `decision_head`, `lm_head`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageDeviceProvenance {
    pub stage_name: &'static str,
    pub actual_backend: BackendKind,
    pub device_ordinal: u16,
    pub execution_mode: DeviceExecutionMode,
}

/// End-to-end execution audit record verifying that observed per-stage and per-window placement
/// honors [`RequestedExecutionConfig`] with zero silent CPU fallback or simulated hardware pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionContractAudit {
    pub requested: RequestedExecutionConfig,
    pub readiness_stage: DeviceReadinessStage,
    pub gate_status: HardwareGateStatus,
    pub is_simulated: bool,
    pub actual_primary_backend: BackendKind,
    pub actual_device_ordinal: u16,
    pub actual_execution_mode: DeviceExecutionMode,
    pub stages: Vec<StageDeviceProvenance>,
    pub windows_total: usize,
    pub windows_on_accelerator: usize,
    pub windows_on_cpu: usize,
    pub queue_event_completions: u64,
    pub streamed_h2d_bytes: u64,
    pub dma_event_completions: u64,
    pub fallback_occurred: bool,
    pub error_summary: Option<String>,
}

impl ExecutionContractAudit {
    /// Validates the observed execution record against the requested contract fail-closed.
    pub fn enforce_contract(&self) -> CoreResult<()> {
        if self.is_simulated && self.gate_status == HardwareGateStatus::Pass {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "ExecutionContractAudit::enforce_contract",
                "simulated driver/device is strictly forbidden from reporting HardwareGateStatus::Pass",
            ));
        }
        if let BackendSelectionPolicy::Explicit(expected_kind) = self.requested.backend {
            if self.actual_primary_backend != expected_kind {
                return Err(CoreError::Unsupported(
                    "actual primary backend does not match explicit --backend selection (silent fallback forbidden)",
                ));
            }
            if self.actual_device_ordinal != self.requested.device_ordinal {
                return Err(CoreError::Config(
                    "actual device ordinal does not match explicit --device selection",
                ));
            }
            if expected_kind != BackendKind::Cpu && self.queue_event_completions == 0 {
                return Err(CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "ExecutionContractAudit::enforce_contract",
                    "explicit hardware accelerator execution completed with zero hardware event completions",
                ));
            }
        }
        if self.requested.execution_mode_explicit
            && self.actual_execution_mode != self.requested.execution_mode
        {
            return Err(CoreError::Unsupported(
                "actual execution mode does not match explicit --execution contract",
            ));
        }
        match self.actual_execution_mode {
            DeviceExecutionMode::Resident => {
                if self.fallback_occurred {
                    return Err(CoreError::Unsupported(
                        "resident execution mode forbids fallback to host CPU",
                    ));
                }
                if self.actual_primary_backend != BackendKind::Cpu {
                    if self.windows_on_cpu > 0 || self.windows_on_accelerator != self.windows_total
                    {
                        return Err(CoreError::Unsupported(
                            "resident execution mode detected one or more sliding windows falling back to CPU",
                        ));
                    }
                    for st in &self.stages {
                        // Backbone, KV, MoE, and LM-head stages must stay on the accelerator in Resident mode.
                        // `decision_head` may only run on CPU if explicitly disclosed by stage name AND never hidden.
                        if st.stage_name != "decision_head"
                            && st.actual_backend != self.actual_primary_backend
                        {
                            return Err(CoreError::Unsupported(
                                "resident execution mode detected non-resident backbone/KV/MoE/LM-head stage",
                            ));
                        }
                    }
                }
            }
            DeviceExecutionMode::Streamed => {
                if self.fallback_occurred {
                    return Err(CoreError::Unsupported(
                        "streamed execution mode forbids silent CPU compute fallback",
                    ));
                }
                if self.actual_primary_backend != BackendKind::Cpu
                    && (self.streamed_h2d_bytes == 0 || self.dma_event_completions == 0)
                {
                    return Err(CoreError::Unsupported(
                        "streamed execution mode requires non-zero H2D DMA byte and event accounting",
                    ));
                }
            }
            DeviceExecutionMode::Hybrid => {}
        }
        Ok(())
    }
}

/// Sealed proof token guaranteeing a hardware handle passed live non-simulated `SelfTestPassed`
/// verification before constructing a releasable native execution receipt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedHardwareToken {
    backend: BackendKind,
    device_ordinal: u16,
    arch_tag: String,
    readiness_stage: DeviceReadinessStage,
    self_test_event_completions: u64,
}

impl VerifiedHardwareToken {
    /// Issues a [`VerifiedHardwareToken`] only when `is_simulated == false`, `stage >= SelfTestPassed`,
    /// and `self_test_event_completions >= 1`. Fails closed otherwise.
    pub fn issue_non_simulated(
        backend: BackendKind,
        device_ordinal: u16,
        arch_tag: impl Into<String>,
        readiness_stage: DeviceReadinessStage,
        is_simulated: bool,
        self_test_event_completions: u64,
    ) -> CoreResult<Self> {
        if is_simulated {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "VerifiedHardwareToken::issue_non_simulated",
                "cannot construct VerifiedHardwareToken from a simulated or mock driver",
            ));
        }
        if readiness_stage < DeviceReadinessStage::SelfTestPassed {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "VerifiedHardwareToken::issue_non_simulated",
                format!(
                    "readiness stage `{}` is below required `self_test_passed`",
                    readiness_stage.as_str()
                ),
            ));
        }
        if backend != BackendKind::Cpu && self_test_event_completions == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "VerifiedHardwareToken::issue_non_simulated",
                "accelerator VerifiedHardwareToken requires >= 1 real hardware event completion",
            ));
        }
        let arch_tag = arch_tag.into();
        if arch_tag.trim().is_empty() {
            return Err(CoreError::Config(
                "VerifiedHardwareToken arch_tag must be non-empty",
            ));
        }
        Ok(Self {
            backend,
            device_ordinal,
            arch_tag,
            readiness_stage,
            self_test_event_completions,
        })
    }

    #[must_use]
    pub const fn backend(&self) -> BackendKind {
        self.backend
    }

    #[must_use]
    pub const fn device_ordinal(&self) -> u16 {
        self.device_ordinal
    }

    #[must_use]
    pub fn arch_tag(&self) -> &str {
        &self.arch_tag
    }

    #[must_use]
    pub const fn readiness_stage(&self) -> DeviceReadinessStage {
        self.readiness_stage
    }

    #[must_use]
    pub const fn self_test_event_completions(&self) -> u64 {
        self.self_test_event_completions
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn readiness_ladder_blocks_mere_discovery_or_simulation_from_verified_tiers() {
        for stage in [
            DeviceReadinessStage::Unavailable,
            DeviceReadinessStage::LibraryDiscovered,
            DeviceReadinessStage::LibraryLoaded,
            DeviceReadinessStage::DeviceVisible,
            DeviceReadinessStage::ModuleCompatible,
        ] {
            let axes = stage.to_capability_axes(true, false);
            assert!(!axes.runtime_driver_ready);
            assert!(!axes.calibration_cache_valid);
            assert_eq!(axes.maturity_tier, CapabilityMaturityTier::Compilable);
            assert!(!axes.is_executable());
        }

        // Bootstrap channel opens at ModuleCompatible, while public dispatch stays blocked.
        assert!(
            ExecutionChannel::ControlledSelfTest
                .verify_stage_permitted(DeviceReadinessStage::ModuleCompatible, false, false)
                .is_ok()
        );
        assert!(
            ExecutionChannel::PublicDispatch
                .verify_stage_permitted(DeviceReadinessStage::ModuleCompatible, false, false)
                .is_err()
        );

        // SelfTestPassed unlocks PublicDispatch + CorrectnessVerified, NOT HardwareMeasured/Calibrated.
        let st_axes = DeviceReadinessStage::SelfTestPassed.to_capability_axes(true, false);
        assert!(st_axes.runtime_driver_ready);
        assert!(!st_axes.calibration_cache_valid);
        assert_eq!(
            st_axes.maturity_tier,
            CapabilityMaturityTier::CorrectnessVerified
        );
        assert!(
            ExecutionChannel::PublicDispatch
                .verify_stage_permitted(DeviceReadinessStage::SelfTestPassed, false, false)
                .is_ok()
        );

        // Simulated handles can never mint VerifiedHardwareToken or reach CorrectnessVerified.
        let sim_axes = DeviceReadinessStage::CombinationMeasured.to_capability_axes(true, true);
        assert!(!sim_axes.is_executable());
        assert!(
            VerifiedHardwareToken::issue_non_simulated(
                BackendKind::Rocm,
                0,
                "gfx942",
                DeviceReadinessStage::SelfTestPassed,
                true,
                2,
            )
            .is_err()
        );
        let tok = VerifiedHardwareToken::issue_non_simulated(
            BackendKind::Rocm,
            0,
            "gfx942",
            DeviceReadinessStage::SelfTestPassed,
            false,
            2,
        )
        .unwrap();
        assert_eq!(tok.backend(), BackendKind::Rocm);
        assert_eq!(tok.self_test_event_completions(), 2);
    }

    #[test]
    fn execution_contract_rejects_silent_fallback_and_partial_window_cpu_drift() {
        let req =
            RequestedExecutionConfig::explicit(BackendKind::Rocm, 0, DeviceExecutionMode::Resident);
        let mut audit = ExecutionContractAudit {
            requested: req,
            readiness_stage: DeviceReadinessStage::SelfTestPassed,
            gate_status: HardwareGateStatus::Pass,
            is_simulated: false,
            actual_primary_backend: BackendKind::Rocm,
            actual_device_ordinal: 0,
            actual_execution_mode: DeviceExecutionMode::Resident,
            stages: vec![
                StageDeviceProvenance {
                    stage_name: "backbone",
                    actual_backend: BackendKind::Rocm,
                    device_ordinal: 0,
                    execution_mode: DeviceExecutionMode::Resident,
                },
                StageDeviceProvenance {
                    stage_name: "decision_head",
                    actual_backend: BackendKind::Cpu,
                    device_ordinal: 0,
                    execution_mode: DeviceExecutionMode::Hybrid,
                },
            ],
            windows_total: 8,
            windows_on_accelerator: 8,
            windows_on_cpu: 0,
            queue_event_completions: 16,
            streamed_h2d_bytes: 0,
            dma_event_completions: 0,
            fallback_occurred: false,
            error_summary: None,
        };
        assert!(audit.enforce_contract().is_ok());

        // Single window falling back to CPU in Resident mode MUST fail closed.
        let mut partial_cpu = audit.clone();
        partial_cpu.windows_on_accelerator = 7;
        partial_cpu.windows_on_cpu = 1;
        assert!(partial_cpu.enforce_contract().is_err());

        // Silent backend fallback Rocm -> Cpu MUST fail closed.
        let mut cpu_fallback = audit.clone();
        cpu_fallback.actual_primary_backend = BackendKind::Cpu;
        assert!(cpu_fallback.enforce_contract().is_err());

        // Simulated run claiming HardwareGateStatus::Pass MUST fail closed.
        audit.is_simulated = true;
        assert!(audit.enforce_contract().is_err());
    }

    #[test]
    fn cli_policy_parsers_reject_unknown_values_fail_closed() {
        assert_eq!(
            BackendSelectionPolicy::parse_strict("rocm").unwrap(),
            BackendSelectionPolicy::Explicit(BackendKind::Rocm)
        );
        assert_eq!(
            BackendSelectionPolicy::parse_strict("auto").unwrap(),
            BackendSelectionPolicy::Auto
        );
        assert!(BackendSelectionPolicy::parse_strict("rocm-magic").is_err());
        assert_eq!(
            DeviceExecutionMode::parse_strict("streamed").unwrap(),
            DeviceExecutionMode::Streamed
        );
        assert!(DeviceExecutionMode::parse_strict("auto").is_err());
    }
}
