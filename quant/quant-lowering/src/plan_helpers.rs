//! Internal validation, topological ordering, memory-domain resolution, and cache-key
//! derivation helpers for `tensvode-quant-lowering` (`Q25`, `Q26`, `Q60`).

use std::collections::{BTreeMap, BTreeSet};
use tensvode_quant_core::{
    CanonicalEncoder, CoreError, CoreResult, Digest, FormatKey, OpId, QuantErrorCode,
};
use tensvode_quant_ir::{
    QuantBindingTable, QuantPortSpec, validate_no_host_path, validate_non_empty_id,
};
use tensvode_quant_planner::{MemoryDomainCeiling, MemoryDomainId};

use crate::capability::{KernelKey, ProviderKind, QuantCapabilitySnapshot};
use crate::plan::{PLAN_LOWER_OP, REPACK_CACHE_KEY_DOMAIN, RegionOpNode};

/// Recorded lossless `Conversion::Repack` transition folded into a region's `repack_cache_key`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RepackRecord {
    pub(crate) after_node: String,
    pub(crate) before_node: String,
    pub(crate) from_layout: FormatKey,
    pub(crate) to_layout: FormatKey,
    pub(crate) repack_op: OpId,
}

pub(crate) fn checked_add_u64(lhs: u64, rhs: u64, ctx: &str, msg: &str) -> CoreResult<u64> {
    lhs.checked_add(rhs)
        .ok_or_else(|| CoreError::quant(QuantErrorCode::BlockGeometry, ctx, msg))
}

/// Validates a single [`RegionOpNode`] against `binding_table` and port invariants.
pub(crate) fn validate_region_node(
    node: &RegionOpNode,
    binding_table: &QuantBindingTable,
    ctx: &str,
) -> CoreResult<Digest> {
    validate_non_empty_id("RegionOpNode.node_id", &node.node_id)?;
    validate_no_host_path("RegionOpNode.node_id", &node.node_id)?;
    validate_non_empty_id("RegionOpNode.param_key_id", &node.param_key_id)?;
    validate_no_host_path("RegionOpNode.param_key_id", &node.param_key_id)?;
    validate_non_empty_id("RegionOpNode.format_id", &node.format_id)?;
    validate_no_host_path("RegionOpNode.format_id", &node.format_id)?;
    if node.group_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            ctx,
            format!("node `{}` must declare group_size >= 1", node.node_id),
        ));
    }
    node.input_port.validate()?;
    node.output_port.validate()?;

    let binding = binding_table
        .bindings
        .get(&node.param_key_id)
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                ctx,
                format!(
                    "node `{}` references unbound param_key_id `{}`",
                    node.node_id, node.param_key_id
                ),
            )
        })?;
    if binding.spec.format_id != node.format_id {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            ctx,
            format!(
                "node `{}` format_id `{}` disagrees with bound spec `{}`",
                node.node_id, node.format_id, binding.spec.format_id
            ),
        ));
    }
    if binding.spec.group_size != node.group_size {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            ctx,
            format!(
                "node `{}` group_size {} disagrees with bound spec {}",
                node.node_id, node.group_size, binding.spec.group_size
            ),
        ));
    }
    Ok(binding.variant_id)
}

/// Deterministic topological ordering and canonical edge list produced by [`topological_order_nodes`].
pub(crate) struct TopologicalGraph {
    pub(crate) ordered_nodes: Vec<usize>,
    pub(crate) canonical_edges: Vec<(usize, usize)>,
}

/// Computes a deterministic topological node order (Kahn's algorithm preserving input-index order
/// among ready nodes), rejecting duplicate node IDs, unknown edge endpoints, self-loops, and cycles.
pub(crate) fn topological_order_nodes(
    nodes: &[RegionOpNode],
    edges: &[(String, String)],
) -> CoreResult<TopologicalGraph> {
    if nodes.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            PLAN_LOWER_OP.as_str(),
            "at least one RegionOpNode is required for lowering",
        ));
    }

    let mut id_to_idx: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, node) in nodes.iter().enumerate() {
        if id_to_idx.insert(node.node_id.as_str(), idx).is_some() {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                PLAN_LOWER_OP.as_str(),
                format!("duplicate RegionOpNode id `{}`", node.node_id),
            ));
        }
    }

    let mut unique_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    let mut in_degree: Vec<usize> = vec![0; nodes.len()];

    for (src_id, dst_id) in edges {
        let &src = id_to_idx.get(src_id.as_str()).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                PLAN_LOWER_OP.as_str(),
                format!("edge source node `{src_id}` not found in RegionOpNode list"),
            )
        })?;
        let &dst = id_to_idx.get(dst_id.as_str()).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                PLAN_LOWER_OP.as_str(),
                format!("edge destination node `{dst_id}` not found in RegionOpNode list"),
            )
        })?;
        if src == dst {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                PLAN_LOWER_OP.as_str(),
                format!("self-loop edge on node `{src_id}` is forbidden"),
            ));
        }
        if unique_edges.insert((src, dst)) {
            adj[src].push(dst);
            in_degree[dst] += 1;
        }
    }

    let mut ready: BTreeSet<usize> = BTreeSet::new();
    for (idx, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            ready.insert(idx);
        }
    }

    let mut ordered = Vec::with_capacity(nodes.len());
    while let Some(u) = ready.pop_first() {
        ordered.push(u);
        for &v in &adj[u] {
            in_degree[v] -= 1;
            if in_degree[v] == 0 {
                ready.insert(v);
            }
        }
    }

    if ordered.len() != nodes.len() {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            PLAN_LOWER_OP.as_str(),
            "cycle detected in lowering DAG",
        ));
    }

    let mut topo_pos = vec![0_usize; nodes.len()];
    for (pos, &idx) in ordered.iter().enumerate() {
        topo_pos[idx] = pos;
    }

    let mut canonical_edges: Vec<(usize, usize)> = unique_edges.into_iter().collect();
    canonical_edges.sort_by_key(|&(u, v)| (topo_pos[u], topo_pos[v]));

    Ok(TopologicalGraph {
        ordered_nodes: ordered,
        canonical_edges,
    })
}

/// Resolves a `QuantPortSpec.device` string (e.g., `"metal:0"`, `"cuda:1"`, `"ane:0"`, `"uma0"`)
/// onto a declared [`MemoryDomainId`] inside `ceilings` without ever pooling discrete GPUs (§8.2).
pub fn resolve_memory_domain(
    port_device: &str,
    provider: ProviderKind,
    ceilings: &[MemoryDomainCeiling],
) -> CoreResult<MemoryDomainId> {
    if ceilings.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "resolve_memory_domain",
            "at least one MemoryDomainCeiling is required",
        ));
    }

    // 1. Exact domain string match.
    if let Some(c) = ceilings.iter().find(|c| c.domain.as_str() == port_device) {
        return Ok(c.domain.clone());
    }

    // 2. Canonicalized colon-stripped match (e.g., `cuda:0` -> `cuda0`, `metal:0` -> `metal0`).
    let stripped = port_device.replace(':', "");
    if let Some(c) = ceilings.iter().find(|c| c.domain.as_str() == stripped) {
        return Ok(c.domain.clone());
    }

    // 3. Provider alias normalization with preserved device index (never collapses distinct indices).
    let (prefix, idx_suffix) = split_device_prefix_index(&stripped);
    for alias in provider_domain_aliases(prefix, provider) {
        let candidate = format!("{alias}{idx_suffix}");
        if let Some(c) = ceilings.iter().find(|c| c.domain.as_str() == candidate) {
            return Ok(c.domain.clone());
        }
    }

    // 4. Unified-memory (UMA) mapping for UMA-capable providers (`Metal`, `AppleNeuralRegion`, `Cpu`, etc.).
    if provider.supports_uma_domain() {
        if !idx_suffix.is_empty() {
            let indexed_uma = format!("uma{idx_suffix}");
            if let Some(c) = ceilings.iter().find(|c| c.domain.as_str() == indexed_uma) {
                return Ok(c.domain.clone());
            }
        }
        let uma_domains: Vec<&MemoryDomainCeiling> =
            ceilings.iter().filter(|c| c.domain.is_uma()).collect();
        if uma_domains.len() == 1 {
            return Ok(uma_domains[0].domain.clone());
        }
    }

    // 5. CPU host-pinned memory domain fallback when provider is Cpu.
    if provider == ProviderKind::Cpu
        && let Some(c) = ceilings
            .iter()
            .find(|c| c.domain.as_str() == "host_pinned" || c.domain.as_str() == "cpu0")
    {
        return Ok(c.domain.clone());
    }

    Err(CoreError::quant(
        QuantErrorCode::DomainMismatch,
        "resolve_memory_domain",
        format!(
            "port device `{port_device}` (provider={provider}) does not match any declared MemoryDomainCeiling"
        ),
    ))
}

fn split_device_prefix_index(s: &str) -> (&str, &str) {
    let digit_start = s
        .rfind(|ch: char| !ch.is_ascii_digit())
        .map_or(0, |pos| pos + 1);
    (&s[..digit_start], &s[digit_start..])
}

fn provider_domain_aliases(prefix: &str, provider: ProviderKind) -> &'static [&'static str] {
    match (prefix, provider) {
        ("intel_level_zero" | "xpu" | "level_zero", _) | (_, ProviderKind::IntelLevelZero) => {
            &["xpu", "intel_level_zero"]
        }
        ("ascend_cann" | "cann" | "npu", _) | (_, ProviderKind::AscendCann) => {
            &["cann", "ascend_cann"]
        }
        ("webgpu" | "wgpu", _) | (_, ProviderKind::WebGpu) => &["wgpu", "webgpu"],
        ("ane" | "apple_neural_region", _) | (_, ProviderKind::AppleNeuralRegion) => {
            &["ane", "apple_neural_region", "uma"]
        }
        ("metal", _) | (_, ProviderKind::Metal) => &["metal", "uma"],
        ("cuda", _) | (_, ProviderKind::Cuda) => &["cuda"],
        ("rocm" | "hip", _) | (_, ProviderKind::Rocm) => &["rocm"],
        ("vulkan" | "vk", _) | (_, ProviderKind::Vulkan) => &["vulkan"],
        ("cpu" | "host", _) | (_, ProviderKind::Cpu) => &["cpu", "uma"],
    }
}

/// Computes a hardware/driver/alignment/repack-bound canonical `repack_cache_key` (`Q26`, `TVQ1:repack_cache_key`).
pub(crate) fn compute_repack_cache_key(
    binding_id: &Digest,
    caps: &QuantCapabilitySnapshot,
    prefill_kernel: &KernelKey,
    decode_kernel: &KernelKey,
    variant_ids: &[Digest],
    repacks: &[RepackRecord],
) -> Digest {
    let mut enc = CanonicalEncoder::new();
    enc.write_digest(binding_id);
    enc.write_str(&caps.device_fingerprint);
    caps.provider.canonical_encode(&mut enc);
    enc.write_str(&caps.arch_tag);
    enc.write_str(&caps.driver_version);
    enc.write_u64(caps.alignment_bytes);
    enc.write_bool(caps.is_effectively_simulated());
    prefill_kernel.canonical_encode(&mut enc);
    decode_kernel.canonical_encode(&mut enc);

    enc.write_u64(variant_ids.len() as u64);
    for vid in variant_ids {
        enc.write_digest(vid);
    }

    let mut sorted_repacks: Vec<&RepackRecord> = repacks.iter().collect();
    sorted_repacks.sort_by(|a, b| {
        a.after_node
            .cmp(&b.after_node)
            .then_with(|| a.before_node.cmp(&b.before_node))
            .then_with(|| a.from_layout.id.cmp(&b.from_layout.id))
            .then_with(|| a.to_layout.id.cmp(&b.to_layout.id))
    });
    enc.write_u64(sorted_repacks.len() as u64);
    for rec in sorted_repacks {
        enc.write_str(&rec.after_node);
        enc.write_str(&rec.before_node);
        enc.write_str(&rec.from_layout.id);
        enc.write_str(&rec.to_layout.id);
        enc.write_str(rec.repack_op.as_str());
    }

    enc.finish_domain(REPACK_CACHE_KEY_DOMAIN)
}

/// Verifies that heterogeneous fan-out input ports and reduce output ports share identical
/// mathematical semantics (`domain`, `dtype`, `shape`, `activation_protocol`,
/// `unfolded_paired_scale`, `hadamard_domain`), permitting distinct devices/layouts across branches.
pub(crate) fn check_moe_branch_ports_compatible(
    label: &str,
    shared_port: &QuantPortSpec,
    routed_port: &QuantPortSpec,
    routed_node_id: &str,
) -> CoreResult<()> {
    if shared_port.domain != routed_port.domain {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "lower_heterogeneous_moe_pair",
            format!(
                "{label} domain mismatch between shared branch ({:?}) and routed node `{routed_node_id}` ({:?})",
                shared_port.domain, routed_port.domain
            ),
        ));
    }
    if shared_port.dtype != routed_port.dtype {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "lower_heterogeneous_moe_pair",
            format!(
                "{label} dtype mismatch between shared branch ({:?}) and routed node `{routed_node_id}` ({:?})",
                shared_port.dtype, routed_port.dtype
            ),
        ));
    }
    if shared_port.shape != routed_port.shape {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "lower_heterogeneous_moe_pair",
            format!(
                "{label} shape mismatch between shared branch ({:?}) and routed node `{routed_node_id}` ({:?})",
                shared_port.shape, routed_port.shape
            ),
        ));
    }
    if shared_port.activation_protocol != routed_port.activation_protocol {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "lower_heterogeneous_moe_pair",
            format!(
                "{label} activation protocol mismatch between shared branch ({:?}) and routed node `{routed_node_id}` ({:?})",
                shared_port.activation_protocol, routed_port.activation_protocol
            ),
        ));
    }
    if shared_port.unfolded_paired_scale != routed_port.unfolded_paired_scale {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "lower_heterogeneous_moe_pair",
            format!(
                "{label} unfolded paired scale mismatch between shared branch ({:?}) and routed node `{routed_node_id}` ({:?})",
                shared_port.unfolded_paired_scale, routed_port.unfolded_paired_scale
            ),
        ));
    }
    if shared_port.hadamard_domain != routed_port.hadamard_domain {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "lower_heterogeneous_moe_pair",
            format!(
                "{label} Hadamard rotation domain mismatch between shared branch ({:?}) and routed node `{routed_node_id}` ({:?})",
                shared_port.hadamard_domain, routed_port.hadamard_domain
            ),
        ));
    }
    Ok(())
}

/// Ensures non-CPU accelerator branches participating in a dual-event barrier declare device event support.
pub(crate) fn enforce_branch_device_event_support(
    branch_label: &str,
    provider: ProviderKind,
    prefill: &KernelKey,
    decode: &KernelKey,
) -> CoreResult<()> {
    if provider.is_hardware_accelerator()
        && (!prefill.supports_device_event || !decode.supports_device_event)
    {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "lower_heterogeneous_moe_pair",
            format!(
                "{branch_label} on {provider} requires supports_device_event=true for dual-event barrier (prefill={}, decode={})",
                prefill.supports_device_event, decode.supports_device_event
            ),
        ));
    }
    Ok(())
}
