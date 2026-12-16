//! Quantized operator dispatch routing through `QuantKernelRegistry` + D08 `QuantPortSpec`
//! validation (`Q22`).

use tensvode_backend_device::{
    DeviceDescriptor, QuantKernelAuditEntry, QuantKernelQuery, QuantKernelRegistration,
    QuantKernelRegistry,
};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ir::{Conversion, QuantPortSpec, classify_port_transition};

/// Structured request to route a quantized graph edge and operator onto a qualified kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantDispatchRequest {
    pub query: QuantKernelQuery,
    pub producer_port: QuantPortSpec,
    pub consumer_port: QuantPortSpec,
    pub allow_explicit_bridge_or_repack: bool,
    pub allow_lossy_requantize: bool,
}

/// Verified routing decision returned by [`QuantDispatcher::route`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantDispatchDecision {
    pub selected_kernel: QuantKernelRegistration,
    pub port_conversion: Conversion,
    pub audit_trail: Vec<QuantKernelAuditEntry>,
}

/// Deterministic quantized dispatcher combining D08 `QuantPortSpec` validation with
/// 4-axis `QuantKernelRegistry` selection (`Q22`).
#[derive(Clone, Debug, Default)]
pub struct QuantDispatcher {
    registry: QuantKernelRegistry,
}

impl QuantDispatcher {
    #[must_use]
    pub fn new(registry: QuantKernelRegistry) -> Self {
        Self { registry }
    }

    pub fn register_kernel(&mut self, reg: QuantKernelRegistration) -> CoreResult<()> {
        self.registry.register(reg)
    }

    #[must_use]
    pub const fn registry(&self) -> &QuantKernelRegistry {
        &self.registry
    }

    /// Validates both producer & consumer `QuantPortSpec` contracts (D08 5-dimensional
    /// compatibility) and selects the highest-grade native kernel matching `req.query`.
    pub fn route(&self, req: &QuantDispatchRequest) -> CoreResult<QuantDispatchDecision> {
        let port_conversion = validate_and_classify_ports(
            &req.producer_port,
            &req.consumer_port,
            req.allow_explicit_bridge_or_repack,
            req.allow_lossy_requantize,
        )?;
        let (selected, audit_trail) = self.registry.select(&req.query)?;
        Ok(QuantDispatchDecision {
            selected_kernel: selected.clone(),
            port_conversion,
            audit_trail,
        })
    }

    /// Validates `QuantPortSpec` and resolves a quantized kernel for a specific `DeviceDescriptor`,
    /// refusing any device that only claims scalar dtype support without a genuine native kernel.
    pub fn route_for_device(
        &self,
        device: &DeviceDescriptor,
        req: &QuantDispatchRequest,
    ) -> CoreResult<QuantDispatchDecision> {
        let port_conversion = validate_and_classify_ports(
            &req.producer_port,
            &req.consumer_port,
            req.allow_explicit_bridge_or_repack,
            req.allow_lossy_requantize,
        )?;
        let (selected, audit_trail) = self.registry.resolve_for_device(device, &req.query)?;
        Ok(QuantDispatchDecision {
            selected_kernel: selected.clone(),
            port_conversion,
            audit_trail,
        })
    }
}

/// Validates producer/consumer `QuantPortSpec` well-formedness and enforces D08 edge rules.
pub fn validate_and_classify_ports(
    producer: &QuantPortSpec,
    consumer: &QuantPortSpec,
    allow_explicit_bridge_or_repack: bool,
    allow_lossy_requantize: bool,
) -> CoreResult<Conversion> {
    producer.validate()?;
    consumer.validate()?;

    let conversion = classify_port_transition(producer, consumer);
    match &conversion {
        Conversion::Reuse => Ok(conversion),
        Conversion::Repack { .. } | Conversion::Bridge { .. } => {
            if allow_explicit_bridge_or_repack {
                Ok(conversion)
            } else {
                Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "QuantDispatcher::validate_and_classify_ports",
                    format!(
                        "port transition requires explicit bridge/repack ({conversion:?}) which is disallowed on this dispatch path"
                    ),
                ))
            }
        }
        Conversion::Requantize {
            allow_secondary_loss,
            ..
        } => {
            if allow_lossy_requantize && *allow_secondary_loss {
                Ok(conversion)
            } else {
                Err(CoreError::quant(
                    QuantErrorCode::LossyNotAuthorized,
                    "QuantDispatcher::validate_and_classify_ports",
                    "lossy port requantization requires explicit authorization",
                ))
            }
        }
        Conversion::Reject { code, detail } => Err(CoreError::quant(
            *code,
            "QuantDispatcher::validate_and_classify_ports",
            detail.clone(),
        )),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_device::{
        BackendKind, CapabilityMaturityTier, FallbackPolicy, QuantKernelTier, QuantMathKind,
        QuantPhase,
    };
    use tensvode_core_dtype::DType;
    use tensvode_core_types::{ByteSize, DeviceId};
    use tensvode_quant_ir::{ActivationQuantProtocol, Digest, OpId, QuantDomain};

    fn make_port(
        device: &str,
        layout_id: &str,
        domain: QuantDomain,
        act: ActivationQuantProtocol,
        hadamard: Option<Digest>,
    ) -> QuantPortSpec {
        QuantPortSpec {
            dtype: DType::FP16,
            shape: vec![1, 4096],
            domain,
            device: device.to_string(),
            layout_id: layout_id.to_string(),
            activation_protocol: act,
            unfolded_paired_scale: None,
            hadamard_domain: hadamard,
        }
    }

    fn make_kernel(
        id: &str,
        backend: BackendKind,
        arch: &str,
        tier: QuantKernelTier,
        math: QuantMathKind,
        is_sim: bool,
        event: bool,
    ) -> QuantKernelRegistration {
        QuantKernelRegistration {
            kernel_id: id.to_string(),
            backend,
            op: OpId::LinearGemvV1,
            phase: QuantPhase::Decode,
            arch_tag: arch.to_string(),
            format_id: "tv.sym_int4_v1".to_string(),
            group_size: 32,
            accum_dtype: DType::FP32,
            actual_math: math,
            tier,
            supports_device_event: event,
            is_host_simulation: is_sim,
            maturity: CapabilityMaturityTier::HardwareMeasured,
        }
    }

    #[test]
    fn t_q22_pos_routes_highest_grade_native_kernel_with_valid_quant_ports() {
        let mut dispatcher = QuantDispatcher::new(QuantKernelRegistry::new());
        dispatcher
            .register_kernel(make_kernel(
                "cuda.dequant_fp16",
                BackendKind::Cuda,
                "sm_90",
                QuantKernelTier::Tier2GenericShader,
                QuantMathKind::DequantToFp16,
                false,
                true,
            ))
            .unwrap();
        dispatcher
            .register_kernel(make_kernel(
                "cuda.wgmma_native",
                BackendKind::Cuda,
                "sm_90",
                QuantKernelTier::Tier0HardwareNative,
                QuantMathKind::NativeTensorCore,
                false,
                true,
            ))
            .unwrap();

        let p = make_port(
            "cuda:0",
            "row_major_f16",
            QuantDomain::Activation,
            ActivationQuantProtocol::None,
            None,
        );
        let req = QuantDispatchRequest {
            query: QuantKernelQuery {
                backend: BackendKind::Cuda,
                op: OpId::LinearGemvV1,
                phase: QuantPhase::Decode,
                arch_tag: "sm_90".to_string(),
                format_id: "tv.sym_int4_v1".to_string(),
                group_size: 32,
                accum_dtype: DType::FP32,
                require_device_event: true,
                require_hardware_native: true,
                fallback_policy: FallbackPolicy::Deny,
            },
            producer_port: p.clone(),
            consumer_port: p,
            allow_explicit_bridge_or_repack: false,
            allow_lossy_requantize: false,
        };

        let decision = dispatcher.route(&req).unwrap();
        assert_eq!(decision.selected_kernel.kernel_id, "cuda.wgmma_native");
        assert_eq!(decision.port_conversion, Conversion::Reuse);
        assert_eq!(decision.audit_trail.len(), 2);

        // Explicit Hadamard bridge allowed when opted in.
        let h_id = Digest::hash_domain("hadamard", b"b64");
        let rotated_consumer = make_port(
            "cuda:0",
            "row_major_f16",
            QuantDomain::Activation,
            ActivationQuantProtocol::None,
            Some(h_id),
        );
        let bridge_req = QuantDispatchRequest {
            consumer_port: rotated_consumer,
            allow_explicit_bridge_or_repack: true,
            ..req
        };
        let bridge_decision = dispatcher.route(&bridge_req).unwrap();
        assert!(matches!(
            bridge_decision.port_conversion,
            Conversion::Bridge {
                op: OpId::RotationForwardV1,
                ..
            }
        ));
    }

    #[test]
    fn t_q22_neg_rejects_port_mismatch_host_sim_and_scalar_masquerade() {
        let mut dispatcher = QuantDispatcher::new(QuantKernelRegistry::new());
        dispatcher
            .register_kernel(make_kernel(
                "rocm.sim_fake",
                BackendKind::Rocm,
                "gfx942",
                QuantKernelTier::Tier0HardwareNative,
                QuantMathKind::NativeTensorCore,
                true,
                true,
            ))
            .unwrap();
        dispatcher
            .register_kernel(make_kernel(
                "rocm.scalar_fake",
                BackendKind::Rocm,
                "gfx942",
                QuantKernelTier::Tier0HardwareNative,
                QuantMathKind::ScalarReference,
                false,
                true,
            ))
            .unwrap();

        let p_act = make_port(
            "rocm:0",
            "row_major_f16",
            QuantDomain::Activation,
            ActivationQuantProtocol::None,
            None,
        );
        let p_kv = make_port(
            "rocm:0",
            "row_major_f16",
            QuantDomain::KvCache,
            ActivationQuantProtocol::None,
            None,
        );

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

        // 1. Cross-domain port mismatch -> DomainMismatch (exit 54).
        let dom_err = dispatcher
            .route(&QuantDispatchRequest {
                query: query.clone(),
                producer_port: p_act.clone(),
                consumer_port: p_kv,
                allow_explicit_bridge_or_repack: true,
                allow_lossy_requantize: false,
            })
            .unwrap_err();
        assert_eq!(dom_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
        assert_eq!(dom_err.cli_exit_code(), 54);

        // 2. Host-sim and scalar-only registrations -> KernelUnsupported (exit 60).
        let sim_err = dispatcher
            .route(&QuantDispatchRequest {
                query: query.clone(),
                producer_port: p_act.clone(),
                consumer_port: p_act.clone(),
                allow_explicit_bridge_or_repack: false,
                allow_lossy_requantize: false,
            })
            .unwrap_err();
        assert_eq!(
            sim_err.quant_code(),
            Some(QuantErrorCode::KernelUnsupported)
        );
        assert_eq!(sim_err.cli_exit_code(), 60);

        // 3. DeviceDescriptor supporting FP32 scalar dtype cannot masquerade as quantized HW.
        let dev = DeviceDescriptor {
            id: DeviceId(0),
            generation: 1,
            kind: BackendKind::Rocm,
            name: "MI300X".to_string(),
            arch_tag: "gfx942".to_string(),
            unified_memory: false,
            total_memory: ByteSize(192 * 1024 * 1024 * 1024),
            warp_or_simd_width: 64,
            supported_dtypes: vec![DType::FP32, DType::FP16],
        };
        let masq_err = dispatcher
            .route_for_device(
                &dev,
                &QuantDispatchRequest {
                    query,
                    producer_port: p_act.clone(),
                    consumer_port: p_act,
                    allow_explicit_bridge_or_repack: false,
                    allow_lossy_requantize: false,
                },
            )
            .unwrap_err();
        assert_eq!(
            masq_err.quant_code(),
            Some(QuantErrorCode::KernelUnsupported)
        );
        assert_eq!(masq_err.cli_exit_code(), 60);
    }
}
