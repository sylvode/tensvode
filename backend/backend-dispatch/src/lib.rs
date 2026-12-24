//! `tensvode-backend-dispatch` — Deterministic selection and diagnostic auditing of verified compute backends.

pub mod quant_dispatch;

pub use quant_dispatch::{
    QuantDispatchDecision, QuantDispatchRequest, QuantDispatcher, validate_and_classify_ports,
};

use std::sync::Arc;
use tensvode_backend_core::{ComputeBackend, LogicalOpKind};
use tensvode_backend_device::{BackendKind, BackendSelectionPolicy, RequestedExecutionConfig};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ByteSize;

/// Structured requirements for deterministic backend selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchRequirements {
    pub preferred_kind: Option<BackendKind>,
    pub required_dtype: DType,
    pub required_memory: ByteSize,
    pub required_ops: Vec<LogicalOpKind>,
    pub require_backward: bool,
}

/// Device-ordinal-aware requirements locking explicit `(BackendKind, device_ordinal)` selection
/// with zero silent fallback to sibling GPUs or host CPU (`D14`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopedDispatchRequirements {
    pub preferred_kind: Option<BackendKind>,
    pub preferred_device_ordinal: Option<u16>,
    pub required_dtype: DType,
    pub required_memory: ByteSize,
    pub required_ops: Vec<LogicalOpKind>,
    pub require_backward: bool,
}

/// Audit decision per registered backend provider explaining acceptance or rejection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchAuditEntry {
    pub backend_name: String,
    pub kind: BackendKind,
    pub accepted: bool,
    pub reason: &'static str,
}

#[derive(Default)]
pub struct BackendRegistry {
    providers: Vec<Arc<dyn ComputeBackend>>,
}

impl BackendRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, backend: Arc<dyn ComputeBackend>) {
        self.providers.push(backend);
    }

    pub fn select(
        &self,
        preferred: Option<BackendKind>,
        required_dtype: DType,
        required_memory: ByteSize,
        require_backward: bool,
    ) -> CoreResult<Arc<dyn ComputeBackend>> {
        let req = DispatchRequirements {
            preferred_kind: preferred,
            required_dtype,
            required_memory,
            required_ops: vec![LogicalOpKind::MatMul],
            require_backward,
        };
        self.select_with_requirements(&req).map(|(b, _)| b)
    }

    /// Selects a backend strictly honoring [`RequestedExecutionConfig`] (`--backend`, `--device`,
    /// `--execution`), rejecting mismatched device ordinals and forbidding silent fallback to CPU
    /// when [`BackendSelectionPolicy::Explicit`] is requested (`D14`).
    pub fn select_with_execution_config(
        &self,
        cfg: &RequestedExecutionConfig,
        required_dtype: DType,
        required_memory: ByteSize,
        required_ops: &[LogicalOpKind],
        require_backward: bool,
    ) -> CoreResult<(Arc<dyn ComputeBackend>, Vec<DispatchAuditEntry>)> {
        let (preferred_kind, preferred_device_ordinal) = match cfg.backend {
            BackendSelectionPolicy::Explicit(kind) => (Some(kind), Some(cfg.device_ordinal)),
            BackendSelectionPolicy::Auto => {
                let ord = if cfg.device_ordinal != 0 {
                    Some(cfg.device_ordinal)
                } else {
                    None
                };
                (None, ord)
            }
        };
        let ops = if required_ops.is_empty() {
            vec![LogicalOpKind::MatMul]
        } else {
            required_ops.to_vec()
        };
        let scoped = ScopedDispatchRequirements {
            preferred_kind,
            preferred_device_ordinal,
            required_dtype,
            required_memory,
            required_ops: ops,
            require_backward,
        };
        self.select_with_scoped_requirements(&scoped)
    }

    /// Evaluates all registered backends deterministically, preferring hardware accelerators with larger
    /// memory headroom when `preferred_kind` is `None`, and returning a complete diagnostic trail.
    pub fn select_with_requirements(
        &self,
        req: &DispatchRequirements,
    ) -> CoreResult<(Arc<dyn ComputeBackend>, Vec<DispatchAuditEntry>)> {
        let scoped = ScopedDispatchRequirements {
            preferred_kind: req.preferred_kind,
            preferred_device_ordinal: None,
            required_dtype: req.required_dtype,
            required_memory: req.required_memory,
            required_ops: req.required_ops.clone(),
            require_backward: req.require_backward,
        };
        self.select_with_scoped_requirements(&scoped)
    }

    /// Evaluates all registered backends against [`ScopedDispatchRequirements`], locking explicit
    /// `(BackendKind, device_ordinal)` requests so sibling GPUs with larger VRAM cannot hijack an
    /// explicit ordinal and unavailable explicit backends never fall back to CPU.
    pub fn select_with_scoped_requirements(
        &self,
        req: &ScopedDispatchRequirements,
    ) -> CoreResult<(Arc<dyn ComputeBackend>, Vec<DispatchAuditEntry>)> {
        let mut audit = Vec::with_capacity(self.providers.len());
        let mut best: Option<(u32, u64, usize)> = None;

        for (idx, cand) in self.providers.iter().enumerate() {
            let desc = cand.descriptor();
            if let Some(pref) = req.preferred_kind
                && desc.kind != pref
            {
                audit.push(DispatchAuditEntry {
                    backend_name: desc.name.clone(),
                    kind: desc.kind,
                    accepted: false,
                    reason: "backend kind does not match explicit preference",
                });
                continue;
            }
            if let Some(ord) = req.preferred_device_ordinal
                && desc.id.0 != ord
            {
                audit.push(DispatchAuditEntry {
                    backend_name: desc.name.clone(),
                    kind: desc.kind,
                    accepted: false,
                    reason: "device ordinal does not match explicit --device selection",
                });
                continue;
            }
            if !desc.supports_dtype(req.required_dtype) {
                audit.push(DispatchAuditEntry {
                    backend_name: desc.name.clone(),
                    kind: desc.kind,
                    accepted: false,
                    reason: "required dtype unsupported by device descriptor",
                });
                continue;
            }
            if desc.total_memory < req.required_memory {
                audit.push(DispatchAuditEntry {
                    backend_name: desc.name.clone(),
                    kind: desc.kind,
                    accepted: false,
                    reason: "device total_memory below required budget",
                });
                continue;
            }
            let ops_ok = req
                .required_ops
                .iter()
                .all(|&op| cand.supports_op(op, req.required_dtype, req.require_backward));
            if !ops_ok {
                audit.push(DispatchAuditEntry {
                    backend_name: desc.name.clone(),
                    kind: desc.kind,
                    accepted: false,
                    reason: "missing required LogicalOpKind or backward kernel capability",
                });
                continue;
            }
            audit.push(DispatchAuditEntry {
                backend_name: desc.name.clone(),
                kind: desc.kind,
                accepted: true,
                reason: "qualified",
            });

            let kind_rank = match desc.kind {
                BackendKind::Cuda
                | BackendKind::Metal
                | BackendKind::Cann
                | BackendKind::Rocm
                | BackendKind::IntelXpu => 3,
                BackendKind::Cpu => 2,
                BackendKind::Vulkan | BackendKind::Wgpu => 1,
            };
            let mem_score = desc.total_memory.0 as u64;
            let key = (kind_rank, mem_score);
            if best.is_none_or(|(br, bm, _)| key > (br, bm)) {
                best = Some((kind_rank, mem_score, idx));
            }
        }

        if let Some((_, _, winner_idx)) = best {
            Ok((Arc::clone(&self.providers[winner_idx]), audit))
        } else if req.preferred_kind.is_some() || req.preferred_device_ordinal.is_some() {
            Err(CoreError::Unsupported(
                "explicit --backend / --device selection is unavailable in BackendRegistry (silent fallback forbidden)",
            ))
        } else {
            Err(CoreError::Unsupported(
                "no registered backend satisfies device/dtype/memory/operator requirements",
            ))
        }
    }

    #[must_use]
    pub fn registered_count(&self) -> usize {
        self.providers.len()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_core::ExecutionContext;
    use tensvode_backend_device::DeviceDescriptor;
    use tensvode_core_types::DeviceId;

    struct DummyBackend {
        desc: DeviceDescriptor,
        has_bwd: bool,
    }

    impl ComputeBackend for DummyBackend {
        fn descriptor(&self) -> &DeviceDescriptor {
            &self.desc
        }
        fn supports_op(&self, _op: LogicalOpKind, dtype: DType, backward: bool) -> bool {
            self.desc.supports_dtype(dtype) && (!backward || self.has_bwd)
        }
        fn matmul_f32(
            &self,
            _a: &[f32],
            _b: &[f32],
            _m: usize,
            _k: usize,
            _n: usize,
            _ctx: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            Ok(Vec::new())
        }
        fn rmsnorm_f32(
            &self,
            _x: &[f32],
            _w: &[f32],
            _eps: f32,
            _h: usize,
            _ctx: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn selects_qualified_backend_and_records_rejection_reasons() {
        let mut reg = BackendRegistry::new();
        reg.register(Arc::new(DummyBackend {
            desc: DeviceDescriptor {
                id: DeviceId(0),
                generation: 1,
                kind: BackendKind::Vulkan,
                name: "vk-stub".to_string(),
                arch_tag: "stub".to_string(),
                unified_memory: false,
                total_memory: ByteSize(0),
                warp_or_simd_width: 0,
                supported_dtypes: vec![],
            },
            has_bwd: false,
        }));
        reg.register(Arc::new(DummyBackend {
            desc: DeviceDescriptor {
                id: DeviceId(1),
                generation: 1,
                kind: BackendKind::Cpu,
                name: "cpu-ref".to_string(),
                arch_tag: "avx512".to_string(),
                unified_memory: true,
                total_memory: ByteSize(64 * 1024 * 1024),
                warp_or_simd_width: 16,
                supported_dtypes: vec![DType::FP32],
            },
            has_bwd: true,
        }));

        let req = DispatchRequirements {
            preferred_kind: None,
            required_dtype: DType::FP32,
            required_memory: ByteSize(1024),
            required_ops: vec![LogicalOpKind::MatMul, LogicalOpKind::Attention],
            require_backward: true,
        };
        let (chosen, trail) = reg.select_with_requirements(&req).unwrap();
        assert_eq!(chosen.descriptor().kind, BackendKind::Cpu);
        assert_eq!(trail.len(), 2);
        assert!(!trail[0].accepted);
        assert!(trail[1].accepted);
    }

    #[test]
    fn explicit_execution_config_locks_backend_and_ordinal_with_zero_silent_fallback() {
        use tensvode_backend_device::DeviceExecutionMode;

        let mut reg = BackendRegistry::new();
        reg.register(Arc::new(DummyBackend {
            desc: DeviceDescriptor {
                id: DeviceId(0),
                generation: 1,
                kind: BackendKind::Cpu,
                name: "cpu-host".to_string(),
                arch_tag: "x86_64".to_string(),
                unified_memory: true,
                total_memory: ByteSize(128_usize << 30),
                warp_or_simd_width: 16,
                supported_dtypes: vec![DType::FP32],
            },
            has_bwd: false,
        }));
        reg.register(Arc::new(DummyBackend {
            desc: DeviceDescriptor {
                id: DeviceId(0),
                generation: 1,
                kind: BackendKind::Rocm,
                name: "rocm-rx9070xt-ord0".to_string(),
                arch_tag: "gfx1201".to_string(),
                unified_memory: false,
                total_memory: ByteSize(16_usize << 30),
                warp_or_simd_width: 32,
                supported_dtypes: vec![DType::FP32],
            },
            has_bwd: false,
        }));
        reg.register(Arc::new(DummyBackend {
            desc: DeviceDescriptor {
                id: DeviceId(1),
                generation: 1,
                kind: BackendKind::Rocm,
                name: "rocm-mi300x-ord1".to_string(),
                arch_tag: "gfx942".to_string(),
                unified_memory: false,
                total_memory: ByteSize(192_usize << 30),
                warp_or_simd_width: 64,
                supported_dtypes: vec![DType::FP32],
            },
            has_bwd: false,
        }));

        // Explicit `--backend rocm --device 0` MUST select ordinal 0 (16 GiB) even though ordinal 1 has 192 GiB.
        let cfg_ord0 =
            RequestedExecutionConfig::explicit(BackendKind::Rocm, 0, DeviceExecutionMode::Resident);
        let (chosen0, trail0) = reg
            .select_with_execution_config(&cfg_ord0, DType::FP32, ByteSize(1024), &[], false)
            .unwrap();
        assert_eq!(chosen0.descriptor().kind, BackendKind::Rocm);
        assert_eq!(chosen0.descriptor().id, DeviceId(0));
        assert_eq!(chosen0.descriptor().arch_tag, "gfx1201");
        assert_eq!(
            trail0[2].reason,
            "device ordinal does not match explicit --device selection"
        );

        // Explicit `--backend rocm --device 1` selects ordinal 1.
        let cfg_ord1 =
            RequestedExecutionConfig::explicit(BackendKind::Rocm, 1, DeviceExecutionMode::Resident);
        let (chosen1, _) = reg
            .select_with_execution_config(&cfg_ord1, DType::FP32, ByteSize(1024), &[], false)
            .unwrap();
        assert_eq!(chosen1.descriptor().kind, BackendKind::Rocm);
        assert_eq!(chosen1.descriptor().id, DeviceId(1));

        // Negative control 1: nonexistent ordinal `--backend rocm --device 2` MUST fail closed (never fall back to CPU!).
        let cfg_bad_ord =
            RequestedExecutionConfig::explicit(BackendKind::Rocm, 2, DeviceExecutionMode::Resident);
        assert!(
            reg.select_with_execution_config(&cfg_bad_ord, DType::FP32, ByteSize(1024), &[], false)
                .is_err()
        );

        // Negative control 2: unavailable explicit `--backend cuda --device 0` MUST fail closed (never fall back to CPU or ROCm!).
        let cfg_missing_cuda =
            RequestedExecutionConfig::explicit(BackendKind::Cuda, 0, DeviceExecutionMode::Resident);
        assert!(
            reg.select_with_execution_config(
                &cfg_missing_cuda,
                DType::FP32,
                ByteSize(1024),
                &[],
                false,
            )
            .is_err()
        );
    }
}
