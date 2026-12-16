//! `tensvode-backend-dispatch` — Deterministic selection and diagnostic auditing of verified compute backends.

pub mod quant_dispatch;

pub use quant_dispatch::{
    QuantDispatchDecision, QuantDispatchRequest, QuantDispatcher, validate_and_classify_ports,
};

use std::sync::Arc;
use tensvode_backend_core::{ComputeBackend, LogicalOpKind};
use tensvode_backend_device::BackendKind;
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

    /// Evaluates all registered backends deterministically, preferring hardware accelerators with larger
    /// memory headroom when `preferred_kind` is `None`, and returning a complete diagnostic trail.
    pub fn select_with_requirements(
        &self,
        req: &DispatchRequirements,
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
}
