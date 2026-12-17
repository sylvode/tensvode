//! Heterogeneous MoE shared/routed dual-event barrier lowering (`Q60`, §9.1, §9.4).

use std::collections::BTreeSet;
use tensvode_quant_core::{
    CancelToken, CoreError, CoreResult, OpId, QuantErrorCode, checked_numel_u64,
};
use tensvode_quant_ir::{QuantBindingTable, validate_no_host_path, validate_non_empty_id};
use tensvode_quant_planner::{
    ExecutionPhase, MemoryAllocation, MemoryDomainCeiling, MemoryTimelineLedger,
};

use crate::capability::{
    FallbackPolicy, KernelKey, KernelPhase, QuantCapabilitySnapshot, select_best_kernel,
};
use crate::plan::{
    BARRIER_PROTOCOL_V1, BridgeStep, LoweredQuantRegion, ParallelBranchBarrier, RegionOpNode,
};
use crate::plan_helpers::{
    check_moe_branch_ports_compatible, checked_add_u64, compute_repack_cache_key,
    enforce_branch_device_event_support, resolve_memory_domain, validate_region_node,
};

/// Partitions a shared expert (`AppleNeuralRegion` or GPU) and routed experts (`Metal` or GPU)
/// into a fail-closed dual-event [`ParallelBranchBarrier`] (`Q60`, §9.1, §9.4).
///
/// Validates:
/// - Distinct prefill and decode kernel selection per branch (including `ConfirmedAne` enforcement
///   when `shared_node.require_attributed_ane` is `true`).
/// - Hardware device-event capability on non-CPU branches for `"fan_out_wait_all_reduce_commit.v1"`.
/// - Mathematical port compatibility for fan-out input and reduce output across branches.
/// - Concurrent dual-branch memory feasibility via [`MemoryTimelineLedger::enforce`] (including
///   explicit cross-domain staging when branches reside on distinct memory domains).
#[allow(clippy::too_many_arguments)]
pub fn lower_heterogeneous_moe_pair(
    region_id: impl Into<String>,
    binding_table: &QuantBindingTable,
    shared_node: &RegionOpNode,
    routed_nodes: &[RegionOpNode],
    shared_caps: &QuantCapabilitySnapshot,
    routed_caps: &QuantCapabilitySnapshot,
    ceilings: &[MemoryDomainCeiling],
    fallback: FallbackPolicy,
    cancel: &CancelToken,
) -> CoreResult<ParallelBranchBarrier> {
    lower_heterogeneous_moe_pair_with_ledger(
        region_id,
        binding_table,
        shared_node,
        routed_nodes,
        shared_caps,
        routed_caps,
        ceilings,
        None,
        fallback,
        cancel,
    )
}

/// Same as [`lower_heterogeneous_moe_pair`] while accumulating branch workspaces on top of an
/// existing [`MemoryTimelineLedger`] (`A2-M7`).
#[allow(clippy::too_many_arguments)]
pub fn lower_heterogeneous_moe_pair_with_ledger(
    region_id: impl Into<String>,
    binding_table: &QuantBindingTable,
    shared_node: &RegionOpNode,
    routed_nodes: &[RegionOpNode],
    shared_caps: &QuantCapabilitySnapshot,
    routed_caps: &QuantCapabilitySnapshot,
    ceilings: &[MemoryDomainCeiling],
    base_ledger: Option<&MemoryTimelineLedger>,
    fallback: FallbackPolicy,
    cancel: &CancelToken,
) -> CoreResult<ParallelBranchBarrier> {
    let ctx = "lower_heterogeneous_moe_pair";
    cancel.check(ctx)?;
    let region_id = region_id.into();
    validate_non_empty_id("ParallelBranchBarrier.region_id", &region_id)?;
    validate_no_host_path("ParallelBranchBarrier.region_id", &region_id)?;
    binding_table.validate()?;
    shared_caps.validate()?;
    routed_caps.validate()?;

    if routed_nodes.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            ctx,
            "routed_nodes must contain at least one routed expert node",
        ));
    }

    let binding_id = binding_table.binding_id();
    let shared_variant = validate_region_node(shared_node, binding_table, ctx)?;
    if let Some(pref) = shared_node.prefer_provider
        && pref != shared_caps.provider
        && fallback == FallbackPolicy::Deny
    {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            ctx,
            format!(
                "shared node `{}` prefers {pref} but shared_caps targets {} under fallback=deny",
                shared_node.node_id, shared_caps.provider
            ),
        ));
    }

    let shared_prefill = select_best_kernel(
        shared_caps,
        KernelPhase::Prefill,
        &shared_node.format_id,
        shared_node.group_size,
        fallback,
        shared_node.require_attributed_ane,
    )?;
    let shared_decode = select_best_kernel(
        shared_caps,
        KernelPhase::Decode,
        &shared_node.format_id,
        shared_node.group_size,
        fallback,
        shared_node.require_attributed_ane,
    )?;
    enforce_branch_device_event_support(
        "shared_branch",
        shared_prefill.provider,
        shared_prefill,
        shared_decode,
    )?;
    if shared_decode.provider != shared_prefill.provider {
        enforce_branch_device_event_support(
            "shared_branch_decode",
            shared_decode.provider,
            shared_prefill,
            shared_decode,
        )?;
    }

    let mut routed_variants = Vec::with_capacity(routed_nodes.len());
    let mut routed_node_ids = Vec::with_capacity(routed_nodes.len());
    let mut seen_ids = BTreeSet::new();
    seen_ids.insert(shared_node.node_id.as_str());
    let mut routed_kernels: Option<(&KernelKey, &KernelKey)> = None;

    for rnode in routed_nodes {
        cancel.check(ctx)?;
        if !seen_ids.insert(rnode.node_id.as_str()) {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                ctx,
                format!(
                    "duplicate node_id `{}` in heterogeneous MoE pair",
                    rnode.node_id
                ),
            ));
        }
        let rvar = validate_region_node(rnode, binding_table, ctx)?;
        if let Some(pref) = rnode.prefer_provider
            && pref != routed_caps.provider
            && fallback == FallbackPolicy::Deny
        {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                ctx,
                format!(
                    "routed node `{}` prefers {pref} but routed_caps targets {} under fallback=deny",
                    rnode.node_id, routed_caps.provider
                ),
            ));
        }
        check_moe_branch_ports_compatible(
            "fan_out_input",
            &shared_node.input_port,
            &rnode.input_port,
            &rnode.node_id,
        )?;
        check_moe_branch_ports_compatible(
            "reduce_output",
            &shared_node.output_port,
            &rnode.output_port,
            &rnode.node_id,
        )?;

        let rp = select_best_kernel(
            routed_caps,
            KernelPhase::Prefill,
            &rnode.format_id,
            rnode.group_size,
            fallback,
            rnode.require_attributed_ane,
        )?;
        let rd = select_best_kernel(
            routed_caps,
            KernelPhase::Decode,
            &rnode.format_id,
            rnode.group_size,
            fallback,
            rnode.require_attributed_ane,
        )?;
        match routed_kernels {
            None => routed_kernels = Some((rp, rd)),
            Some((prev_p, prev_d)) => {
                if prev_p != rp || prev_d != rd {
                    return Err(CoreError::quant(
                        QuantErrorCode::DomainMismatch,
                        ctx,
                        format!(
                            "routed node `{}` selected different kernels than sibling routed nodes; bucket heterogeneous formats separately",
                            rnode.node_id
                        ),
                    ));
                }
            }
        }
        routed_variants.push(rvar);
        routed_node_ids.push(rnode.node_id.clone());
    }

    let (routed_prefill, routed_decode) = routed_kernels.ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            ctx,
            "missing routed kernel selection",
        )
    })?;
    enforce_branch_device_event_support(
        "routed_branch",
        routed_prefill.provider,
        routed_prefill,
        routed_decode,
    )?;
    if routed_decode.provider != routed_prefill.provider {
        enforce_branch_device_event_support(
            "routed_branch_decode",
            routed_decode.provider,
            routed_prefill,
            routed_decode,
        )?;
    }

    let shared_prefill_domain = resolve_memory_domain(
        &shared_node.output_port.device,
        shared_prefill.provider,
        ceilings,
    )?;
    let shared_decode_domain = resolve_memory_domain(
        &shared_node.output_port.device,
        shared_decode.provider,
        ceilings,
    )?;
    let routed_prefill_domain = resolve_memory_domain(
        &routed_nodes[0].output_port.device,
        routed_prefill.provider,
        ceilings,
    )?;
    let routed_decode_domain = resolve_memory_domain(
        &routed_nodes[0].output_port.device,
        routed_decode.provider,
        ceilings,
    )?;
    // Validate ALL routed_nodes (not only routed_nodes[0]) share consistent output device & domains (A2-M7).
    for rnode in routed_nodes.iter().skip(1) {
        if rnode.output_port.device != routed_nodes[0].output_port.device {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                ctx,
                format!(
                    "routed node `{}` output device `{}` differs from routed_nodes[0] `{}`",
                    rnode.node_id, rnode.output_port.device, routed_nodes[0].output_port.device
                ),
            ));
        }
        let _ = resolve_memory_domain(&rnode.input_port.device, routed_prefill.provider, ceilings)?;
        let _ =
            resolve_memory_domain(&rnode.output_port.device, routed_prefill.provider, ceilings)?;
        let _ = resolve_memory_domain(&rnode.input_port.device, routed_decode.provider, ceilings)?;
        let _ = resolve_memory_domain(&rnode.output_port.device, routed_decode.provider, ceilings)?;
    }

    let mut ledger = base_ledger.cloned().unwrap_or_default();
    if shared_prefill.tile_workspace_bytes > 0 {
        ledger.add_allocation(MemoryAllocation {
            allocation_id: format!("moe_shared:{region_id}:prefill"),
            domain: shared_prefill_domain.clone(),
            bytes: shared_prefill.tile_workspace_bytes,
            phases: vec![ExecutionPhase::PrefillPeak],
            shared_uma_physical_id: None,
            role: "moe_shared_tile_prefill".to_string(),
        })?;
    }
    if shared_decode.tile_workspace_bytes > 0 {
        ledger.add_allocation(MemoryAllocation {
            allocation_id: format!("moe_shared:{region_id}:decode"),
            domain: shared_decode_domain.clone(),
            bytes: shared_decode.tile_workspace_bytes,
            phases: vec![ExecutionPhase::MultiSlotDecodePeak],
            shared_uma_physical_id: None,
            role: "moe_shared_tile_decode".to_string(),
        })?;
    }
    if routed_prefill.tile_workspace_bytes > 0 {
        ledger.add_allocation(MemoryAllocation {
            allocation_id: format!("moe_routed:{region_id}:prefill"),
            domain: routed_prefill_domain.clone(),
            bytes: routed_prefill.tile_workspace_bytes,
            phases: vec![ExecutionPhase::PrefillPeak],
            shared_uma_physical_id: None,
            role: "moe_routed_tile_prefill".to_string(),
        })?;
    }
    if routed_decode.tile_workspace_bytes > 0 {
        ledger.add_allocation(MemoryAllocation {
            allocation_id: format!("moe_routed:{region_id}:decode"),
            domain: routed_decode_domain.clone(),
            bytes: routed_decode.tile_workspace_bytes,
            phases: vec![ExecutionPhase::MultiSlotDecodePeak],
            shared_uma_physical_id: None,
            role: "moe_routed_tile_decode".to_string(),
        })?;
    }

    // Charge explicit transfer staging buffer if the two branches do not share a memory domain.
    let mut routed_bridges = Vec::new();
    let mut transfer_staging_bytes = 0_u64;
    if shared_prefill_domain != routed_prefill_domain
        || shared_decode_domain != routed_decode_domain
    {
        let numel = checked_numel_u64(&shared_node.output_port.shape)?;
        let elem_bytes = shared_node.output_port.dtype.element_bytes() as u64;
        transfer_staging_bytes = numel.checked_mul(elem_bytes).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                ctx,
                "cross-domain reduce staging bytes u64 overflow",
            )
        })?;
        if transfer_staging_bytes > 0 {
            if shared_prefill_domain != routed_prefill_domain {
                ledger.add_allocation(MemoryAllocation {
                    allocation_id: format!("moe_transfer_staging:{region_id}:prefill"),
                    domain: routed_prefill_domain,
                    bytes: transfer_staging_bytes,
                    phases: vec![ExecutionPhase::PrefillPeak],
                    shared_uma_physical_id: None,
                    role: "moe_cross_domain_reduce_staging".to_string(),
                })?;
            }
            if shared_decode_domain != routed_decode_domain {
                ledger.add_allocation(MemoryAllocation {
                    allocation_id: format!("moe_transfer_staging:{region_id}:decode"),
                    domain: routed_decode_domain,
                    bytes: transfer_staging_bytes,
                    phases: vec![ExecutionPhase::MultiSlotDecodePeak],
                    shared_uma_physical_id: None,
                    role: "moe_cross_domain_reduce_staging".to_string(),
                })?;
            }
            routed_bridges.push(BridgeStep {
                bridge_id: format!("bridge:{region_id}:shared_to_routed_reduce"),
                after_node: shared_node.node_id.clone(),
                before_node: routed_nodes[0].node_id.clone(),
                op: OpId::MoeReduceV1,
                workspace_bytes: transfer_staging_bytes,
                latency_cost_us: transfer_staging_bytes
                    .div_ceil(1024 * 1024)
                    .saturating_mul(20)
                    .max(1),
            });
        }
    }

    cancel.check(ctx)?;
    let _report = ledger.enforce(ceilings)?;

    let shared_cache_key = compute_repack_cache_key(
        &binding_id,
        shared_caps,
        shared_prefill,
        shared_decode,
        &[shared_variant],
        &[],
    );
    let routed_cache_key = compute_repack_cache_key(
        &binding_id,
        routed_caps,
        routed_prefill,
        routed_decode,
        &routed_variants,
        &[],
    );

    let shared_branch = LoweredQuantRegion {
        region_id: format!("{region_id}:shared"),
        provider: shared_prefill.provider,
        prefill_kernel: shared_prefill.clone(),
        decode_kernel: shared_decode.clone(),
        nodes: vec![shared_node.node_id.clone()],
        bridges: Vec::new(),
        repack_cache_key: shared_cache_key,
        workspace_bytes: shared_prefill
            .tile_workspace_bytes
            .max(shared_decode.tile_workspace_bytes),
    };
    let routed_workspace = checked_add_u64(
        routed_prefill
            .tile_workspace_bytes
            .max(routed_decode.tile_workspace_bytes),
        transfer_staging_bytes,
        ctx,
        "routed_branch workspace overflow",
    )?;
    let routed_branch = LoweredQuantRegion {
        region_id: format!("{region_id}:routed"),
        provider: routed_prefill.provider,
        prefill_kernel: routed_prefill.clone(),
        decode_kernel: routed_decode.clone(),
        nodes: routed_node_ids,
        bridges: routed_bridges,
        repack_cache_key: routed_cache_key,
        workspace_bytes: routed_workspace,
    };

    Ok(ParallelBranchBarrier {
        region_id,
        shared_branch,
        routed_branch,
        barrier_protocol: BARRIER_PROTOCOL_V1.to_string(),
        fail_closed_no_partial_commit: true,
        branch_order_invariant: true,
    })
}
