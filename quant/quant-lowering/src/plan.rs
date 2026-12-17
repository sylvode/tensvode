//! Physical execution plan data structures, canonical `TVQ1:quant_exec_plan` digests,
//! and lowering entrypoints (`plan.lower.v1`, `Q25`, `Q60`, §4.2, §9.1, §9.4).

pub use crate::lower::{lower_quant_plan, lower_quant_plan_with_ledger};
pub use crate::moe_pair::{lower_heterogeneous_moe_pair, lower_heterogeneous_moe_pair_with_ledger};
pub use crate::plan_helpers::resolve_memory_domain;

use serde::{Deserialize, Serialize};
use tensvode_quant_core::{CanonicalEncoder, CoreError, CoreResult, Digest, OpId, QuantErrorCode};
use tensvode_quant_ir::{QuantPortSpec, validate_no_host_path, validate_non_empty_id};

use crate::capability::{KernelKey, KernelPhase, ProviderKind};
use crate::plan_helpers::checked_add_u64;

/// Canonical domain tag for `QuantExecutionPlan` SHA-256 digests (`TVQ1:quant_exec_plan`).
pub const QUANT_EXEC_PLAN_DOMAIN: &str = "quant_exec_plan";
/// Canonical domain tag for lossless repack cache keys (`TVQ1:repack_cache_key`).
pub const REPACK_CACHE_KEY_DOMAIN: &str = "repack_cache_key";
/// Canonical dual-event barrier protocol identifier for heterogeneous MoE pairs (`Q60`).
pub const BARRIER_PROTOCOL_V1: &str = "fan_out_wait_all_reduce_commit.v1";
/// Registered versioned operator identifier for plan lowering (§5.1 row 41).
pub const PLAN_LOWER_OP: OpId = OpId::PlanLowerV1;

/// Logical operator node entering quantized lowering (`Q25`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegionOpNode {
    pub node_id: String,
    pub param_key_id: String,
    pub format_id: String,
    pub group_size: u32,
    pub input_port: QuantPortSpec,
    pub output_port: QuantPortSpec,
    pub prefer_provider: Option<ProviderKind>,
    pub require_attributed_ane: bool,
}

/// Explicit runtime adapter bridge inserted on an incompatible edge transition (§4.2, `Q25`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BridgeStep {
    pub bridge_id: String,
    pub after_node: String,
    pub before_node: String,
    pub op: OpId,
    pub workspace_bytes: u64,
    pub latency_cost_us: u64,
}

impl BridgeStep {
    /// Validates bridge identifier hygiene.
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("BridgeStep.bridge_id", &self.bridge_id)?;
        validate_no_host_path("BridgeStep.bridge_id", &self.bridge_id)?;
        validate_non_empty_id("BridgeStep.after_node", &self.after_node)?;
        validate_no_host_path("BridgeStep.after_node", &self.after_node)?;
        validate_non_empty_id("BridgeStep.before_node", &self.before_node)?;
        validate_no_host_path("BridgeStep.before_node", &self.before_node)?;
        Ok(())
    }

    /// Encodes all bridge fields deterministically into a `TVQ1:` byte stream.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.bridge_id);
        enc.write_str(&self.after_node);
        enc.write_str(&self.before_node);
        enc.write_str(self.op.as_str());
        enc.write_u64(self.workspace_bytes);
        enc.write_u64(self.latency_cost_us);
    }
}

/// Lowered execution region binding distinct prefill and decode kernels plus explicit bridges (`Q25`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoweredQuantRegion {
    pub region_id: String,
    pub provider: ProviderKind,
    pub prefill_kernel: KernelKey,
    pub decode_kernel: KernelKey,
    pub nodes: Vec<String>,
    pub bridges: Vec<BridgeStep>,
    pub repack_cache_key: Digest,
    pub workspace_bytes: u64,
}

impl LoweredQuantRegion {
    /// Validates region metadata, kernel phase specialization, and embedded bridges.
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("LoweredQuantRegion.region_id", &self.region_id)?;
        validate_no_host_path("LoweredQuantRegion.region_id", &self.region_id)?;
        self.prefill_kernel.validate()?;
        self.decode_kernel.validate()?;
        if self.prefill_kernel.phase != KernelPhase::Prefill {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "LoweredQuantRegion::validate",
                format!(
                    "region `{}` prefill_kernel `{}` has wrong phase {}",
                    self.region_id, self.prefill_kernel.kernel_id, self.prefill_kernel.phase
                ),
            ));
        }
        if self.decode_kernel.phase != KernelPhase::Decode {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "LoweredQuantRegion::validate",
                format!(
                    "region `{}` decode_kernel `{}` has wrong phase {}",
                    self.region_id, self.decode_kernel.kernel_id, self.decode_kernel.phase
                ),
            ));
        }
        if self.nodes.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "LoweredQuantRegion::validate",
                format!("region `{}` must contain at least one node", self.region_id),
            ));
        }
        for node_id in &self.nodes {
            validate_non_empty_id("LoweredQuantRegion.nodes", node_id)?;
            validate_no_host_path("LoweredQuantRegion.nodes", node_id)?;
        }
        for bridge in &self.bridges {
            bridge.validate()?;
        }
        Ok(())
    }

    /// Encodes all semantic region fields deterministically into a `TVQ1:` byte stream.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.region_id);
        self.provider.canonical_encode(enc);
        self.prefill_kernel.canonical_encode(enc);
        self.decode_kernel.canonical_encode(enc);
        enc.write_u64(self.nodes.len() as u64);
        for node_id in &self.nodes {
            enc.write_str(node_id);
        }
        enc.write_u64(self.bridges.len() as u64);
        for bridge in &self.bridges {
            bridge.canonical_encode(enc);
        }
        enc.write_digest(&self.repack_cache_key);
        enc.write_u64(self.workspace_bytes);
    }
}

/// Heterogeneous parallel MoE branch pair governed by a fail-closed dual-event barrier (`Q60`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParallelBranchBarrier {
    pub region_id: String,
    pub shared_branch: LoweredQuantRegion,
    pub routed_branch: LoweredQuantRegion,
    pub barrier_protocol: String,
    pub fail_closed_no_partial_commit: bool,
    pub branch_order_invariant: bool,
}

impl ParallelBranchBarrier {
    /// Validates region hygiene, both branches, and fail-closed barrier invariants.
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("ParallelBranchBarrier.region_id", &self.region_id)?;
        validate_no_host_path("ParallelBranchBarrier.region_id", &self.region_id)?;
        self.shared_branch.validate()?;
        self.routed_branch.validate()?;
        if self.barrier_protocol != BARRIER_PROTOCOL_V1 {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "ParallelBranchBarrier::validate",
                format!(
                    "unsupported barrier_protocol `{}` (expected `{BARRIER_PROTOCOL_V1}`)",
                    self.barrier_protocol
                ),
            ));
        }
        if !self.fail_closed_no_partial_commit || !self.branch_order_invariant {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "ParallelBranchBarrier::validate",
                "ParallelBranchBarrier requires fail_closed_no_partial_commit=true and branch_order_invariant=true",
            ));
        }
        Ok(())
    }

    /// Encodes all barrier fields deterministically into a `TVQ1:` byte stream.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.region_id);
        self.shared_branch.canonical_encode(enc);
        self.routed_branch.canonical_encode(enc);
        enc.write_str(&self.barrier_protocol);
        enc.write_bool(self.fail_closed_no_partial_commit);
        enc.write_bool(self.branch_order_invariant);
    }
}

/// Device-bound physical execution plan decoupled from `GraphSpec` and `QuantBindingTable` (§4, `Q25`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantExecutionPlan {
    pub graph_id: Digest,
    pub binding_id: Digest,
    pub device_fingerprint: String,
    pub regions: Vec<LoweredQuantRegion>,
    pub parallel_barriers: Vec<ParallelBranchBarrier>,
    pub total_bridge_workspace_bytes: u64,
    pub plan_id: Digest,
}

impl QuantExecutionPlan {
    /// Encodes all semantic fields excluding `plan_id` into a `TVQ1:` byte stream.
    pub fn canonical_encode_body(&self, enc: &mut CanonicalEncoder) {
        enc.write_digest(&self.graph_id);
        enc.write_digest(&self.binding_id);
        enc.write_str(&self.device_fingerprint);
        enc.write_u64(self.regions.len() as u64);
        for region in &self.regions {
            region.canonical_encode(enc);
        }
        enc.write_u64(self.parallel_barriers.len() as u64);
        for barrier in &self.parallel_barriers {
            barrier.canonical_encode(enc);
        }
        enc.write_u64(self.total_bridge_workspace_bytes);
    }

    /// Computes the canonical `TVQ1:quant_exec_plan` SHA-256 digest.
    #[must_use]
    pub fn compute_plan_id(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        self.canonical_encode_body(&mut enc);
        enc.finish_domain(QUANT_EXEC_PLAN_DOMAIN)
    }

    /// Attaches a validated [`ParallelBranchBarrier`] and deterministically refreshes `plan_id`.
    pub fn attach_parallel_barrier(&mut self, barrier: ParallelBranchBarrier) -> CoreResult<()> {
        barrier.validate()?;
        if self
            .parallel_barriers
            .iter()
            .any(|b| b.region_id == barrier.region_id)
        {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantExecutionPlan::attach_parallel_barrier",
                format!(
                    "duplicate ParallelBranchBarrier region_id `{}`",
                    barrier.region_id
                ),
            ));
        }
        let mut barrier_bridge_bytes = 0_u64;
        for bridge in barrier
            .shared_branch
            .bridges
            .iter()
            .chain(barrier.routed_branch.bridges.iter())
        {
            barrier_bridge_bytes = checked_add_u64(
                barrier_bridge_bytes,
                bridge.workspace_bytes,
                "QuantExecutionPlan::attach_parallel_barrier",
                "barrier bridge workspace u64 overflow",
            )?;
        }
        self.total_bridge_workspace_bytes = checked_add_u64(
            self.total_bridge_workspace_bytes,
            barrier_bridge_bytes,
            "QuantExecutionPlan::attach_parallel_barrier",
            "total_bridge_workspace_bytes u64 overflow",
        )?;
        self.parallel_barriers.push(barrier);
        self.plan_id = self.compute_plan_id();
        Ok(())
    }

    /// Validates all regions, barriers, bridge workspace totals, and `plan_id` integrity.
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id(
            "QuantExecutionPlan.device_fingerprint",
            &self.device_fingerprint,
        )?;
        validate_no_host_path(
            "QuantExecutionPlan.device_fingerprint",
            &self.device_fingerprint,
        )?;
        let mut bridge_sum = 0_u64;
        for region in &self.regions {
            region.validate()?;
            for bridge in &region.bridges {
                bridge_sum = checked_add_u64(
                    bridge_sum,
                    bridge.workspace_bytes,
                    "QuantExecutionPlan::validate",
                    "total_bridge_workspace_bytes u64 overflow",
                )?;
            }
        }
        for barrier in &self.parallel_barriers {
            barrier.validate()?;
            for bridge in barrier
                .shared_branch
                .bridges
                .iter()
                .chain(barrier.routed_branch.bridges.iter())
            {
                bridge_sum = checked_add_u64(
                    bridge_sum,
                    bridge.workspace_bytes,
                    "QuantExecutionPlan::validate",
                    "total_bridge_workspace_bytes u64 overflow",
                )?;
            }
        }
        if bridge_sum != self.total_bridge_workspace_bytes {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantExecutionPlan::validate",
                format!(
                    "total_bridge_workspace_bytes mismatch: recorded {}, actual {}",
                    self.total_bridge_workspace_bytes, bridge_sum
                ),
            ));
        }
        let expected = self.compute_plan_id();
        if self.plan_id != expected {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantExecutionPlan::validate",
                format!(
                    "plan_id mismatch: recorded {}, computed {}",
                    self.plan_id, expected
                ),
            ));
        }
        Ok(())
    }
}
