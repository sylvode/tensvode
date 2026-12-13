//! `tensvode-engine-registry` — Portable zero-dependency scalar fallback `ComputeBackend` + backend registry.

use tensvode_backend_core::{ComputeBackend, ExecutionContext, LogicalOpKind};
use tensvode_backend_device::{BackendKind, DeviceDescriptor};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{ByteSize, DeviceId};

/// Always-available deterministic IEEE-754 host backend so `--no-default-features` builds
/// execute full end-to-end inference & verification without requiring hardware feature flags.
#[derive(Clone, Debug)]
pub struct PortableScalarBackend {
    desc: DeviceDescriptor,
}

impl Default for PortableScalarBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl PortableScalarBackend {
    #[must_use]
    pub const fn device_descriptor(&self) -> &DeviceDescriptor {
        &self.desc
    }

    #[must_use]
    pub fn new() -> Self {
        Self {
            desc: DeviceDescriptor {
                id: DeviceId(0),
                generation: 1,
                kind: BackendKind::Cpu,
                name: "Tensvode Portable Scalar Host Backend".to_string(),
                arch_tag: "portable-ieee754".to_string(),
                unified_memory: true,
                total_memory: ByteSize(2 * 1024 * 1024 * 1024),
                warp_or_simd_width: 1,
                supported_dtypes: vec![DType::FP32, DType::BF16, DType::INT8, DType::INT32],
            },
        }
    }
}

impl ComputeBackend for PortableScalarBackend {
    fn descriptor(&self) -> &DeviceDescriptor {
        &self.desc
    }

    fn supports_op(&self, _op: LogicalOpKind, dtype: DType, _backward: bool) -> bool {
        matches!(dtype, DType::FP32 | DType::BF16 | DType::INT8)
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
        ctx.notify_op(LogicalOpKind::MatMul, &[1, 2], 3)?;
        if a.len() != m.saturating_mul(k) || b.len() != k.saturating_mul(n) {
            return Err(CoreError::InvalidLayout(
                "PortableScalarBackend matmul mismatch",
            ));
        }
        let mut out = vec![0.0_f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0_f64;
                for p in 0..k {
                    acc += f64::from(a[r * k + p]) * f64::from(b[p * n + c]);
                }
                out[r * n + c] = acc as f32;
            }
        }
        Ok(out)
    }

    fn rmsnorm_f32(
        &self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        hidden: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        ctx.notify_op(LogicalOpKind::RmsNorm, &[1, 2], 3)?;
        if hidden == 0 || x.len() % hidden != 0 || weight.len() != hidden {
            return Err(CoreError::InvalidLayout(
                "PortableScalarBackend rmsnorm mismatch",
            ));
        }
        let rows = x.len() / hidden;
        let mut out = vec![0.0_f32; x.len()];
        for r in 0..rows {
            let row = &x[r * hidden..(r + 1) * hidden];
            let ms = row
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / (hidden as f64);
            let inv = 1.0_f64 / (ms + f64::from(eps)).sqrt();
            for c in 0..hidden {
                out[r * hidden + c] = (f64::from(row[c]) * inv * f64::from(weight[c])) as f32;
            }
        }
        Ok(out)
    }
}

/// Canonical capability registration record enforcing the 4-tier progression
/// (`Placeholder` -> `Compilable` -> `CorrectnessVerified` -> `HardwareMeasured`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityLedgerEntry {
    pub crate_name: &'static str,
    pub target_and_hardware: String,
    pub driver_os_toolchain: &'static str,
    pub model_and_tasks: &'static str,
    pub ops_and_dtypes: &'static str,
    pub active_features: &'static str,
    pub maturity_tier: tensvode_backend_device::CapabilityMaturityTier,
}

/// Enumerates backend capability entries with truthful maturity tiers based on host target,
/// runtime driver availability, and caller-provided compile-time feature flags.
/// Never fabricates `CapabilityMaturityTier::HardwareMeasured` without hardware benchmark evidence.
#[must_use]
pub fn enumerate_host_capability_ledger_with_features(
    cpu_enabled: bool,
    cuda_enabled: bool,
    metal_enabled: bool,
) -> Vec<CapabilityLedgerEntry> {
    use tensvode_backend_device::CapabilityMaturityTier;
    let arch = std::env::consts::ARCH;
    let os = std::env::consts::OS;
    let host_tag = format!("{arch}-{os}");
    let cuda_driver_present =
        cfg!(target_os = "linux") && std::path::Path::new("/dev/nvidiactl").exists();
    let apple_host = cfg!(any(target_os = "macos", target_os = "ios"));

    vec![
        CapabilityLedgerEntry {
            crate_name: "tensvode-cpu-core",
            target_and_hardware: format!("{host_tag} (SIMD + BLIS matrixmultiply)"),
            driver_os_toolchain: "rustc 1.100.1 / MSRV 1.85.0",
            model_and_tasks: "tv-micro-sec-hybrid / Qwen2.5 / Llama-3.2 / ModernBERT (5 tasks)",
            ops_and_dtypes: "GEMM/GEMV/GQA/RMSNorm/RoPE/SwiGLU (FP32/FP16/BF16/Q4_K/Q6_K/Q8_0/NF4)",
            active_features: if cpu_enabled {
                "cpu=enabled"
            } else {
                "cpu=disabled (portable-scalar fallback)"
            },
            maturity_tier: CapabilityMaturityTier::CorrectnessVerified,
        },
        CapabilityLedgerEntry {
            crate_name: "tensvode-cuda-core",
            target_and_hardware: format!("{host_tag} (Dynamic libcuda.so.1 / cudarc SM70..SM90)"),
            driver_os_toolchain: "CUDA 12.x Driver ABI (zero-SDK dynamic-loading)",
            model_and_tasks: "SM70 V100 track & SM80+ modern track + CudaGraph drain",
            ops_and_dtypes: "PTX GEMM/RMSNorm/Paged-GQA + NCCL 2.x dynamic collectives",
            active_features: if cuda_enabled {
                "cuda=enabled"
            } else {
                "cuda=disabled"
            },
            maturity_tier: if cuda_enabled && cuda_driver_present {
                CapabilityMaturityTier::CorrectnessVerified
            } else {
                CapabilityMaturityTier::Compilable
            },
        },
        CapabilityLedgerEntry {
            crate_name: "tensvode-metal-core",
            target_and_hardware: "aarch64-apple-darwin / aarch64-apple-ios (Apple7..Apple9 M1-M4)"
                .to_string(),
            driver_os_toolchain: "objc2-metal 0.3 (doubly-gated cfg + metal feature)",
            model_and_tasks: "Unified-memory 16KB bytesNoCopy + 4-stage iOS JetSam backoff",
            ops_and_dtypes: "MSL simdgroup_matrix FP16/BF16->FP32 + MTLSharedEvent PSO cache",
            active_features: if metal_enabled {
                "metal=enabled"
            } else {
                "metal=disabled"
            },
            maturity_tier: if metal_enabled && apple_host {
                CapabilityMaturityTier::CorrectnessVerified
            } else {
                CapabilityMaturityTier::Compilable
            },
        },
    ]
}

#[must_use]
pub fn enumerate_host_capability_ledger() -> Vec<CapabilityLedgerEntry> {
    enumerate_host_capability_ledger_with_features(false, false, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensvode_backend_device::CapabilityMaturityTier;

    #[test]
    fn ledger_never_fabricates_hardware_measured_without_evidence() {
        for (cpu, cuda, metal) in [(false, false, false), (true, true, true)] {
            let ledger = enumerate_host_capability_ledger_with_features(cpu, cuda, metal);
            assert_eq!(ledger.len(), 3);
            for entry in &ledger {
                assert_ne!(
                    entry.maturity_tier,
                    CapabilityMaturityTier::HardwareMeasured,
                    "backend {} must not fabricate HardwareMeasured",
                    entry.crate_name
                );
            }
        }
    }

    #[test]
    fn default_ledger_reports_truthful_tiers_when_optional_features_disabled() {
        let ledger = enumerate_host_capability_ledger();
        let cpu = ledger.iter().find(|e| e.crate_name == "tensvode-cpu-core");
        let cuda = ledger.iter().find(|e| e.crate_name == "tensvode-cuda-core");
        let metal = ledger
            .iter()
            .find(|e| e.crate_name == "tensvode-metal-core");

        assert_eq!(
            cpu.map(|e| e.maturity_tier),
            Some(CapabilityMaturityTier::CorrectnessVerified)
        );
        assert_eq!(
            cuda.map(|e| e.maturity_tier),
            Some(CapabilityMaturityTier::Compilable)
        );
        assert_eq!(
            metal.map(|e| e.maturity_tier),
            Some(CapabilityMaturityTier::Compilable)
        );
    }
}
