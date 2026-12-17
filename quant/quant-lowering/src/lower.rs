//! Quantized execution plan lowering (`plan.lower.v1`, `Q25`, §4.2, §9.1).

use std::collections::BTreeMap;
use tensvode_quant_core::{CancelToken, CoreError, CoreResult, Digest, QuantErrorCode};
use tensvode_quant_ir::{Conversion, QuantBindingTable, classify_port_transition};
use tensvode_quant_planner::{
    ExecutionPhase, MemoryAllocation, MemoryDomainCeiling, MemoryTimelineLedger,
};

use crate::capability::{
    FallbackPolicy, KernelKey, KernelPhase, ProviderKind, QuantCapabilitySnapshot,
    select_best_kernel,
};
use crate::plan::{
    BridgeStep, LoweredQuantRegion, PLAN_LOWER_OP, QuantExecutionPlan, RegionOpNode,
};
use crate::plan_helpers::{
    RepackRecord, TopologicalGraph, checked_add_u64, compute_repack_cache_key,
    resolve_memory_domain, topological_order_nodes, validate_region_node,
};

/// Lowers a validated binding table, operator node graph, and capability snapshot into a
/// deterministic [`QuantExecutionPlan`] (`OpId::PlanLowerV1`, `Q25`).
///
/// Enforces:
/// - Distinct `Prefill` and `Decode` kernel selection per node/region.
/// - Exhaustive edge port transition classification via [`classify_port_transition`]
///   (`Reuse`, lossless `Repack` cache key derivation, explicit `BridgeStep` insertion,
///   or fail-closed `Reject` with exact `QuantErrorCode`).
/// - Peak memory enforcement across all tile and bridge workspaces via
///   [`MemoryTimelineLedger::enforce`] (`QuantErrorCode::BudgetInfeasible`, exit 61 on breach).
/// - Cooperative cancellation via `cancel`.
pub fn lower_quant_plan(
    binding_table: &QuantBindingTable,
    nodes: &[RegionOpNode],
    edges: &[(String, String)],
    caps: &QuantCapabilitySnapshot,
    ceilings: &[MemoryDomainCeiling],
    fallback: FallbackPolicy,
    cancel: &CancelToken,
) -> CoreResult<QuantExecutionPlan> {
    lower_quant_plan_with_ledger(
        binding_table,
        nodes,
        edges,
        caps,
        ceilings,
        None,
        fallback,
        cancel,
    )
}

/// Lowers a quantized plan while folding tile and bridge workspaces onto an optional pre-populated
/// [`MemoryTimelineLedger`] (e.g., containing resident weights and KV cache allocations).
#[allow(clippy::too_many_arguments)]
pub fn lower_quant_plan_with_ledger(
    binding_table: &QuantBindingTable,
    nodes: &[RegionOpNode],
    edges: &[(String, String)],
    caps: &QuantCapabilitySnapshot,
    ceilings: &[MemoryDomainCeiling],
    base_ledger: Option<&MemoryTimelineLedger>,
    fallback: FallbackPolicy,
    cancel: &CancelToken,
) -> CoreResult<QuantExecutionPlan> {
    let ctx = PLAN_LOWER_OP.as_str();
    cancel.check(ctx)?;
    binding_table.validate()?;
    caps.validate()?;

    let TopologicalGraph {
        ordered_nodes,
        canonical_edges,
    } = topological_order_nodes(nodes, edges)?;
    let binding_id = binding_table.binding_id();

    let mut node_variants: Vec<Digest> = vec![Digest::zero(); nodes.len()];
    let mut selected_kernels: Vec<(&KernelKey, &KernelKey)> = Vec::with_capacity(nodes.len());

    for (idx, node) in nodes.iter().enumerate() {
        cancel.check(ctx)?;
        node_variants[idx] = validate_region_node(node, binding_table, ctx)?;
        if let Some(pref) = node.prefer_provider
            && pref != caps.provider
            && fallback == FallbackPolicy::Deny
        {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                ctx,
                format!(
                    "node `{}` prefers provider {pref} but snapshot targets {} under fallback=deny",
                    node.node_id, caps.provider
                ),
            ));
        }
        let prefill = select_best_kernel(
            caps,
            KernelPhase::Prefill,
            &node.format_id,
            node.group_size,
            fallback,
            node.require_attributed_ane,
        )?;
        let decode = select_best_kernel(
            caps,
            KernelPhase::Decode,
            &node.format_id,
            node.group_size,
            fallback,
            node.require_attributed_ane,
        )?;
        selected_kernels.push((prefill, decode));
    }

    // Classify every directed edge via D08 `classify_port_transition`.
    let mut incoming_bridges: BTreeMap<usize, Vec<BridgeStep>> = BTreeMap::new();
    let mut incoming_repacks: BTreeMap<usize, Vec<RepackRecord>> = BTreeMap::new();
    let mut total_bridge_workspace_bytes = 0_u64;

    for &(src_idx, dst_idx) in &canonical_edges {
        cancel.check(ctx)?;
        let src = &nodes[src_idx];
        let dst = &nodes[dst_idx];
        match classify_port_transition(&src.output_port, &dst.input_port) {
            Conversion::Reuse => {}
            Conversion::Repack {
                from_layout,
                to_layout,
                repack_op,
            } => {
                incoming_repacks
                    .entry(dst_idx)
                    .or_default()
                    .push(RepackRecord {
                        after_node: src.node_id.clone(),
                        before_node: dst.node_id.clone(),
                        from_layout,
                        to_layout,
                        repack_op,
                    });
            }
            Conversion::Bridge {
                op,
                workspace_bytes,
                latency_cost_us,
            } => {
                total_bridge_workspace_bytes = checked_add_u64(
                    total_bridge_workspace_bytes,
                    workspace_bytes,
                    ctx,
                    "total_bridge_workspace_bytes u64 overflow",
                )?;
                let step = BridgeStep {
                    bridge_id: format!("bridge:{}->{}:{}", src.node_id, dst.node_id, op.as_str()),
                    after_node: src.node_id.clone(),
                    before_node: dst.node_id.clone(),
                    op,
                    workspace_bytes,
                    latency_cost_us,
                };
                incoming_bridges.entry(dst_idx).or_default().push(step);
            }
            Conversion::Requantize { .. } => {
                return Err(CoreError::quant(
                    QuantErrorCode::LossyNotAuthorized,
                    ctx,
                    format!(
                        "edge `{}` -> `{}` requires lossy requantization, forbidden during plan lowering",
                        src.node_id, dst.node_id
                    ),
                ));
            }
            Conversion::Reject { code, detail } => {
                return Err(CoreError::quant(
                    code,
                    ctx,
                    format!(
                        "edge `{}` -> `{}` rejected: {detail}",
                        src.node_id, dst.node_id
                    ),
                ));
            }
        }
    }

    // Partition ordered nodes into homogeneous execution regions split at kernel/provider/device/bridge boundaries.
    let mut ledger = base_ledger.cloned().unwrap_or_default();
    let mut regions: Vec<LoweredQuantRegion> = Vec::new();

    struct PendingRegion<'a> {
        provider: ProviderKind,
        device: String,
        prefill: &'a KernelKey,
        decode: &'a KernelKey,
        node_indices: Vec<usize>,
        bridges: Vec<BridgeStep>,
        repacks: Vec<RepackRecord>,
    }

    let mut pending: Vec<PendingRegion<'_>> = Vec::new();
    for &node_idx in &ordered_nodes {
        let node = &nodes[node_idx];
        let (prefill, decode) = selected_kernels[node_idx];
        let effective_provider = prefill.provider;
        let node_bridges = incoming_bridges.remove(&node_idx).unwrap_or_default();
        let node_repacks = incoming_repacks.remove(&node_idx).unwrap_or_default();

        let can_merge = pending.last().is_some_and(|cur| {
            cur.provider == effective_provider
                && cur.device == node.output_port.device
                && cur.prefill == prefill
                && cur.decode == decode
                && node_bridges.is_empty()
        });

        if can_merge {
            if let Some(cur) = pending.last_mut() {
                cur.node_indices.push(node_idx);
                cur.repacks.extend(node_repacks);
            }
        } else {
            pending.push(PendingRegion {
                provider: effective_provider,
                device: node.output_port.device.clone(),
                prefill,
                decode,
                node_indices: vec![node_idx],
                bridges: node_bridges,
                repacks: node_repacks,
            });
        }
    }

    for (region_num, part) in pending.into_iter().enumerate() {
        cancel.check(ctx)?;
        let region_id = format!("region_{region_num}");
        let variant_ids: Vec<Digest> = part
            .node_indices
            .iter()
            .map(|&i| node_variants[i])
            .collect();
        let node_ids: Vec<String> = part
            .node_indices
            .iter()
            .map(|&i| nodes[i].node_id.clone())
            .collect();

        let first_node = &nodes[part.node_indices[0]];
        let prefill_domain = resolve_memory_domain(
            &first_node.output_port.device,
            part.prefill.provider,
            ceilings,
        )?;
        let decode_domain = resolve_memory_domain(
            &first_node.output_port.device,
            part.decode.provider,
            ceilings,
        )?;
        for &idx in &part.node_indices {
            let _ = resolve_memory_domain(
                &nodes[idx].input_port.device,
                part.prefill.provider,
                ceilings,
            )?;
            let _ = resolve_memory_domain(
                &nodes[idx].output_port.device,
                part.prefill.provider,
                ceilings,
            )?;
            let _ = resolve_memory_domain(
                &nodes[idx].input_port.device,
                part.decode.provider,
                ceilings,
            )?;
            let _ = resolve_memory_domain(
                &nodes[idx].output_port.device,
                part.decode.provider,
                ceilings,
            )?;
        }

        if part.prefill.tile_workspace_bytes > 0 {
            ledger.add_allocation(MemoryAllocation {
                allocation_id: format!("tile:{region_id}:prefill"),
                domain: prefill_domain.clone(),
                bytes: part.prefill.tile_workspace_bytes,
                phases: vec![ExecutionPhase::PrefillPeak],
                shared_uma_physical_id: None,
                role: "kernel_tile_workspace_prefill".to_string(),
            })?;
        }
        if part.decode.tile_workspace_bytes > 0 {
            ledger.add_allocation(MemoryAllocation {
                allocation_id: format!("tile:{region_id}:decode"),
                domain: decode_domain.clone(),
                bytes: part.decode.tile_workspace_bytes,
                phases: vec![ExecutionPhase::MultiSlotDecodePeak],
                shared_uma_physical_id: None,
                role: "kernel_tile_workspace_decode".to_string(),
            })?;
        }

        let mut region_bridge_bytes = 0_u64;
        for bridge in &part.bridges {
            region_bridge_bytes = checked_add_u64(
                region_bridge_bytes,
                bridge.workspace_bytes,
                ctx,
                "region bridge workspace overflow",
            )?;
            if bridge.workspace_bytes > 0 {
                ledger.add_allocation(MemoryAllocation {
                    allocation_id: format!("bridge_ws:{}", bridge.bridge_id),
                    domain: prefill_domain.clone(),
                    bytes: bridge.workspace_bytes,
                    phases: vec![ExecutionPhase::PrefillPeak],
                    shared_uma_physical_id: None,
                    role: format!("bridge:{}:prefill", bridge.op.as_str()),
                })?;
                ledger.add_allocation(MemoryAllocation {
                    allocation_id: format!("bridge_ws:{}:decode", bridge.bridge_id),
                    domain: decode_domain.clone(),
                    bytes: bridge.workspace_bytes,
                    phases: vec![ExecutionPhase::MultiSlotDecodePeak],
                    shared_uma_physical_id: None,
                    role: format!("bridge:{}:decode", bridge.op.as_str()),
                })?;
            }
        }

        let tile_peak = part
            .prefill
            .tile_workspace_bytes
            .max(part.decode.tile_workspace_bytes);
        let workspace_bytes = checked_add_u64(
            tile_peak,
            region_bridge_bytes,
            ctx,
            "region workspace_bytes overflow",
        )?;

        let repack_cache_key = compute_repack_cache_key(
            &binding_id,
            caps,
            part.prefill,
            part.decode,
            &variant_ids,
            &part.repacks,
        );

        regions.push(LoweredQuantRegion {
            region_id,
            provider: part.provider,
            prefill_kernel: part.prefill.clone(),
            decode_kernel: part.decode.clone(),
            nodes: node_ids,
            bridges: part.bridges,
            repack_cache_key,
            workspace_bytes,
        });
    }

    cancel.check(ctx)?;
    let _report = ledger.enforce(ceilings)?;

    let mut plan = QuantExecutionPlan {
        graph_id: binding_table.graph_id,
        binding_id,
        device_fingerprint: caps.device_fingerprint.clone(),
        regions,
        parallel_barriers: Vec::new(),
        total_bridge_workspace_bytes,
        plan_id: Digest::zero(),
    };
    plan.plan_id = plan.compute_plan_id();
    Ok(plan)
}
