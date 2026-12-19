//! Authoritative full-graph verifier and topological order validator (`A1.03`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

use crate::TV_COMPOSE_SCHEMA_V1;
use crate::graph::{DimExpr, GraphSpec, PortSpec, RegionKind, WeightRef};
use crate::op_registry::{OpRegistry, RegisteredOpSpec};

fn validate_port_shape(
    port: &PortSpec,
    digest: &str,
    node_or_region: &str,
    port_name: &str,
) -> CoreResult<()> {
    for dim in &port.shape {
        match dim {
            DimExpr::Static(0) => {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    digest,
                    Some(node_or_region.to_string()),
                    Some(port_name.to_string()),
                    "positive static dimension",
                    "0",
                    "replace zero static tensor dimension with a positive size or symbolic bound",
                )));
            }
            DimExpr::Symbolic { symbol, min, max } => {
                if symbol.trim().is_empty() {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::PortSemantics,
                        digest,
                        Some(node_or_region.to_string()),
                        Some(port_name.to_string()),
                        "non-empty symbolic dimension name",
                        "<empty>",
                        "provide a valid symbolic dimension identifier",
                    )));
                }
                if let Some(mx) = max
                    && min > mx
                {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::PortSemantics,
                        digest,
                        Some(node_or_region.to_string()),
                        Some(port_name.to_string()),
                        format!("min <= max ({mx})"),
                        format!("min={min} > max={mx}"),
                        "fix symbolic dimension bounds so min <= max",
                    )));
                }
            }
            DimExpr::Static(_) => {}
        }
    }
    Ok(())
}

/// Authoritative full-graph verifier invoked by both [`crate::VerifiedGraph::verify_and_seal`]
/// and [`crate::VerifiedGraph::from_verified_parts`].
///
/// Returns the verified Kahn topological order of node `stable_id`s.
pub fn verify_graph_spec(spec: &GraphSpec, registry: &OpRegistry) -> CoreResult<Vec<String>> {
    let digest = spec.semantic_digest();

    // 1. Schema and opset gate.
    if spec.schema != TV_COMPOSE_SCHEMA_V1 {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            &digest,
            None,
            Some("schema".to_string()),
            TV_COMPOSE_SCHEMA_V1,
            &spec.schema,
            "set schema to \"tv-compose/v1\"",
        )));
    }
    if spec.opset == 0 {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            &digest,
            None,
            Some("opset".to_string()),
            ">= 1",
            "0",
            "declare a positive graph opset version",
        )));
    }

    // 2. Validate root input and output port specs.
    let mut value_port: BTreeMap<&str, &PortSpec> = BTreeMap::new();
    for (inp_name, port) in &spec.inputs {
        if inp_name.trim().is_empty() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                &digest,
                Some("graph.inputs".to_string()),
                None,
                "non-empty graph input name",
                "<empty>",
                "name every declared graph input",
            )));
        }
        validate_port_shape(port, &digest, "graph.inputs", inp_name)?;
        value_port.insert(inp_name.as_str(), port);
    }
    for (out_name, port) in &spec.outputs {
        validate_port_shape(port, &digest, "graph.outputs", out_name)?;
    }

    // 3. Validate node IDs, registered ops, dtypes, port shapes, self-loops, and single-producer SSA.
    let mut node_by_id: BTreeMap<&str, usize> = BTreeMap::new();
    let mut value_producer: BTreeMap<&str, usize> = BTreeMap::new();
    let mut node_op_specs: Vec<&RegisteredOpSpec> = Vec::with_capacity(spec.nodes.len());

    for (idx, node) in spec.nodes.iter().enumerate() {
        if node.stable_id.trim().is_empty() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                &digest,
                Some(format!("node.{idx}")),
                None,
                "non-empty node stable_id",
                "<empty>",
                "assign a unique non-empty stable_id to every node",
            )));
        }
        if node_by_id.insert(node.stable_id.as_str(), idx).is_some() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::GraphCycle,
                &digest,
                Some(node.stable_id.clone()),
                None,
                "unique node stable_id",
                &node.stable_id,
                "assign distinct stable_id values to every graph node",
            )));
        }

        let Some(op_spec) = registry.lookup(&node.op, node.op_version) else {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                &digest,
                Some(node.stable_id.clone()),
                Some(format!("op:{}@v{}", node.op, node.op_version)),
                "registered operator and supported op_version in OpRegistry",
                format!("{}@v{}", node.op, node.op_version),
                "register the operator or use a supported canonical Tensvode op name and version",
            )));
        };
        node_op_specs.push(op_spec);

        if node.inputs.len() < op_spec.min_inputs {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                &digest,
                Some(node.stable_id.clone()),
                Some("inputs".to_string()),
                format!("at least {} inputs for {}", op_spec.min_inputs, node.op),
                node.inputs.len().to_string(),
                "connect all required input values for this operator",
            )));
        }
        if node.outputs.len() < op_spec.min_outputs {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                &digest,
                Some(node.stable_id.clone()),
                Some("outputs".to_string()),
                format!("at least {} outputs for {}", op_spec.min_outputs, node.op),
                node.outputs.len().to_string(),
                "declare all required output values for this operator",
            )));
        }
        for req_in in &op_spec.required_input_ports {
            if !node.input_ports.contains_key(req_in) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    &digest,
                    Some(node.stable_id.clone()),
                    Some(req_in.clone()),
                    format!("required input port `{req_in}`"),
                    "missing",
                    "declare all required typed input ports for this operator",
                )));
            }
        }
        for req_out in &op_spec.required_output_ports {
            if !node.output_ports.contains_key(req_out) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    &digest,
                    Some(node.stable_id.clone()),
                    Some(req_out.clone()),
                    format!("required output port `{req_out}`"),
                    "missing",
                    "declare all required typed output ports for this operator",
                )));
            }
        }

        for (port_name, port_spec) in node.input_ports.iter().chain(node.output_ports.iter()) {
            validate_port_shape(port_spec, &digest, &node.stable_id, port_name)?;
            if !op_spec.supports_dtype(port_spec.dtype) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    &digest,
                    Some(node.stable_id.clone()),
                    Some(port_name.clone()),
                    format!("dtype in {:?}", op_spec.supported_dtypes),
                    format!("{:?}", port_spec.dtype),
                    "insert an explicit cast operator to a supported dtype",
                )));
            }
        }

        if let (Some(layer), Some(max_layers_raw)) =
            (node.physical_layer, node.attrs.get("max_physical_layers"))
            && let Ok(max_layers) = max_layers_raw.parse::<usize>()
            && layer >= max_layers
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                &digest,
                Some(node.stable_id.clone()),
                Some("physical_layer".to_string()),
                format!("< {max_layers}"),
                layer.to_string(),
                "assign physical_layer within declared model depth bounds",
            )));
        }

        for out in &node.outputs {
            if node.inputs.contains(out) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::GraphCycle,
                    &digest,
                    Some(node.stable_id.clone()),
                    Some(out.clone()),
                    "acyclic node",
                    format!("self-loop on {out}"),
                    "remove self-loop or model iteration via a Repeat region",
                )));
            }
            if spec.inputs.contains_key(out) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::GraphCycle,
                    &digest,
                    Some(node.stable_id.clone()),
                    Some(out.clone()),
                    "distinct SSA value not shadowing graph root input",
                    format!("output `{out}` collides with graph input"),
                    "rename node output so it does not shadow a graph input",
                )));
            }
            if value_producer.insert(out.as_str(), idx).is_some() {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::GraphCycle,
                    &digest,
                    Some(node.stable_id.clone()),
                    Some(out.clone()),
                    "single SSA producer",
                    format!("duplicate producer for {out}"),
                    "rename outputs to satisfy single-assignment SSA",
                )));
            }
            if let Some(p) = node.output_ports.get(out) {
                value_port.insert(out.as_str(), p);
            }
        }
    }

    // 4. Input resolution, port compatibility, and DAG edge construction.
    let n = spec.nodes.len();
    let mut indegree = vec![0_usize; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (dst, node) in spec.nodes.iter().enumerate() {
        for inp in &node.inputs {
            if let Some(&src) = value_producer.get(inp.as_str()) {
                adj[src].push(dst);
                indegree[dst] += 1;
            } else if !spec.inputs.contains_key(inp) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    &digest,
                    Some(node.stable_id.clone()),
                    Some(inp.clone()),
                    "declared graph input or upstream node output",
                    inp,
                    "declare the missing value in GraphSpec.inputs or add its producer node",
                )));
            }
            if let Some(actual_port) = value_port.get(inp.as_str()) {
                if let Some(expected_port) = node.input_ports.get(inp) {
                    actual_port.check_compatible(expected_port, &digest, &node.stable_id, inp)?;
                    actual_port
                        .check_quant_port_compatible(expected_port, &node.stable_id)
                        .map_err(|e| {
                            CoreError::compose(ComposeDiagnostic::new(
                                ComposeErrorCode::PortSemantics,
                                &digest,
                                Some(node.stable_id.clone()),
                                Some(inp.clone()),
                                "matching D08 quantized port semantics",
                                e.to_string(),
                                "align device, layout, activation_protocol, unfolded_paired_scale, and hadamard_domain",
                            ))
                        })?;
                } else if actual_port.quant_scale.is_some() {
                    let sem = actual_port.quant_semantics().map_err(|e| {
                        CoreError::compose(ComposeDiagnostic::new(
                            ComposeErrorCode::PortSemantics,
                            &digest,
                            Some(node.stable_id.clone()),
                            Some(inp.clone()),
                            "valid D08 quant semantics",
                            e.to_string(),
                            "fix malformed quant_scale metadata on producer port",
                        ))
                    })?;
                    if sem.activation_protocol.is_some()
                        || sem.unfolded_paired_scale.is_some()
                        || sem.hadamard_domain.is_some()
                    {
                        return Err(CoreError::compose(ComposeDiagnostic::new(
                            ComposeErrorCode::PortSemantics,
                            &digest,
                            Some(node.stable_id.clone()),
                            Some(inp.clone()),
                            "explicit consumer input_ports entry for D08 quantized producer edge",
                            "missing input_ports declaration",
                            "declare consumer input_ports with matching D08 quantization semantics or insert an explicit bridge",
                        )));
                    }
                }
            }
        }
    }

    // 5. Kahn's topological sort for cycle detection (checked before forward-ref order check).
    let mut queue = VecDeque::new();
    for (i, &deg) in indegree.iter().enumerate() {
        if deg == 0 {
            queue.push_back(i);
        }
    }
    let mut topo_order = Vec::with_capacity(n);
    while let Some(u) = queue.pop_front() {
        topo_order.push(spec.nodes[u].stable_id.clone());
        for &v in &adj[u] {
            indegree[v] -= 1;
            if indegree[v] == 0 {
                queue.push_back(v);
            }
        }
    }
    if topo_order.len() != n {
        let first_cyclic = indegree
            .iter()
            .position(|&deg| deg > 0)
            .map(|i| spec.nodes[i].stable_id.clone());
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::GraphCycle,
            &digest,
            first_cyclic,
            None,
            format!("{n} acyclic nodes"),
            format!("cycle across {} nodes", n - topo_order.len()),
            "eliminate cyclic data edges between nodes",
        )));
    }

    // 6. Enforce no forward references in declared node order.
    for (dst, node) in spec.nodes.iter().enumerate() {
        for inp in &node.inputs {
            if let Some(&src) = value_producer.get(inp.as_str())
                && src > dst
            {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    &digest,
                    Some(node.stable_id.clone()),
                    Some(inp.clone()),
                    format!("producer index < consumer index ({dst})"),
                    format!(
                        "forward reference to downstream node `{}` at index {src}",
                        spec.nodes[src].stable_id
                    ),
                    "order producer nodes strictly before their consumers",
                )));
            }
        }
    }

    // 7. Weights table validation, alias read-only/write conflict checks, and node param resolution.
    let mut weights_by_param: BTreeMap<&str, &WeightRef> = BTreeMap::new();
    let mut alias_group_state: BTreeMap<&str, (&str, bool)> = BTreeMap::new();
    for w in &spec.weights {
        w.validate_slice_alignment(&digest)?;
        if let Some(prev) = weights_by_param.insert(w.param_id.as_str(), w) {
            if prev.artifact_sha256 != w.artifact_sha256 {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::WeightDigest,
                    &digest,
                    Some(w.param_id.clone()),
                    Some(w.tensor_key.clone()),
                    &prev.artifact_sha256,
                    &w.artifact_sha256,
                    "all references to the same param_id must bind the exact same artifact SHA-256",
                )));
            }
            if prev.trainable != w.trainable {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::WeightAlias,
                    &digest,
                    Some(w.param_id.clone()),
                    Some(w.tensor_key.clone()),
                    format!("consistent trainable={}", prev.trainable),
                    format!("conflicting trainable={}", w.trainable),
                    "do not mix read-only and writable flags on the same param_id",
                )));
            }
        }
        if let Some(ref ag) = w.alias_group {
            if let Some(&(prev_sha, prev_trainable)) = alias_group_state.get(ag.as_str()) {
                if prev_sha != w.artifact_sha256 {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::WeightDigest,
                        &digest,
                        Some(w.param_id.clone()),
                        Some(ag.clone()),
                        prev_sha,
                        &w.artifact_sha256,
                        "weights sharing an alias_group must reference the same artifact digest",
                    )));
                }
                if prev_trainable != w.trainable {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::WeightAlias,
                        &digest,
                        Some(w.param_id.clone()),
                        Some(ag.clone()),
                        format!("uniform trainable={prev_trainable} across alias_group `{ag}`"),
                        format!(
                            "trainable={} conflicts with shared read-only/writable group",
                            w.trainable
                        ),
                        "clone weight before mutating a shared read-only alias group",
                    )));
                }
            } else {
                alias_group_state.insert(ag.as_str(), (w.artifact_sha256.as_str(), w.trainable));
            }
        }
    }

    for (idx, node) in spec.nodes.iter().enumerate() {
        let op_spec = node_op_specs[idx];
        let overlay_bound = op_spec
            .overlay_binding_attr
            .as_deref()
            .is_some_and(|k| node.attrs.get(k).is_some_and(|v| !v.is_empty()));
        let node_is_read_only = node.effects.iter().any(|e| e == "read_only");
        let node_mutates_param = node
            .effects
            .iter()
            .any(|e| e == "param_write" || e == "mutate_param");

        for param_id in &node.params {
            match weights_by_param.get(param_id.as_str()) {
                Some(wref) => {
                    if node_mutates_param && !wref.trainable {
                        return Err(CoreError::compose(ComposeDiagnostic::new(
                            ComposeErrorCode::WeightAlias,
                            &digest,
                            Some(node.stable_id.clone()),
                            Some(param_id.clone()),
                            "trainable parameter for write effect",
                            "read-only (trainable=false) weight target",
                            "clone or unlock parameter before applying a write effect",
                        )));
                    }
                    if node_is_read_only && node_mutates_param {
                        return Err(CoreError::compose(ComposeDiagnostic::new(
                            ComposeErrorCode::WeightAlias,
                            &digest,
                            Some(node.stable_id.clone()),
                            Some(param_id.clone()),
                            "non-conflicting read/write effects",
                            "both read_only and param_write declared",
                            "separate read-only consumers from parameter writers",
                        )));
                    }
                }
                None if overlay_bound => {}
                None => {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        &digest,
                        Some(node.stable_id.clone()),
                        Some(param_id.clone()),
                        "resolved WeightRef entry in GraphSpec.weights",
                        format!("missing weight ref `{param_id}`"),
                        "bind every node parameter in GraphSpec.weights before verification",
                    )));
                }
            }
        }
    }

    // 8. Verify every declared graph output exists and satisfies port compatibility.
    for (out_name, expected_port) in &spec.outputs {
        if let Some(&prod_idx) = value_producer.get(out_name.as_str()) {
            let producer = &spec.nodes[prod_idx];
            if let Some(actual_port) = producer.output_ports.get(out_name) {
                actual_port.check_compatible(
                    expected_port,
                    &digest,
                    &producer.stable_id,
                    out_name,
                )?;
            }
        } else if !spec.inputs.contains_key(out_name) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                &digest,
                Some("graph.outputs".to_string()),
                Some(out_name.clone()),
                "output produced by a node or graph input",
                format!("dangling graph output `{out_name}`"),
                "produce every declared graph output from a verified node",
            )));
        }
    }

    // 9. State slot integrity, node ownership, and shared read-only write conflict checks.
    let mut state_by_id: BTreeMap<&str, usize> = BTreeMap::new();
    let mut slot_owner: BTreeMap<(usize, String), String> = BTreeMap::new();
    for (s_idx, st) in spec.states.iter().enumerate() {
        if state_by_id.insert(st.state_id.as_str(), s_idx).is_some() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StateIncompatible,
                &digest,
                None,
                Some(st.state_id.clone()),
                "unique state_id",
                &st.state_id,
                "assign a unique state_id per state slot",
            )));
        }
        let kind_key = format!("{:?}", st.kind);
        if let Some(prev_id) =
            slot_owner.insert((st.slot_index, kind_key.clone()), st.state_id.clone())
            && prev_id != st.state_id
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StateIncompatible,
                &digest,
                None,
                Some(st.state_id.clone()),
                "exclusive (slot_index, state_kind) ownership",
                format!(
                    "slot {} ({kind_key}) already owned by {prev_id}",
                    st.slot_index
                ),
                "allocate distinct slot indices for distinct state entries",
            )));
        }

        for reader in &st.readers {
            if !node_by_id.contains_key(reader.as_str()) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StateIncompatible,
                    &digest,
                    Some(reader.clone()),
                    Some(st.state_id.clone()),
                    "existing reader node stable_id",
                    format!("dangling state reader `{reader}`"),
                    "reference only declared graph nodes in state.readers",
                )));
            }
        }
        for writer in &st.writers {
            let Some(&w_idx) = node_by_id.get(writer.as_str()) else {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StateIncompatible,
                    &digest,
                    Some(writer.clone()),
                    Some(st.state_id.clone()),
                    "existing writer node stable_id",
                    format!("dangling state writer `{writer}`"),
                    "reference only declared graph nodes in state.writers",
                )));
            };
            if spec.nodes[w_idx].effects.iter().any(|e| e == "read_only") {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StateIncompatible,
                    &digest,
                    Some(writer.clone()),
                    Some(st.state_id.clone()),
                    "mutable state writer without read_only effect",
                    format!("read_only node `{writer}` listed as state writer"),
                    "remove read_only node from state.writers or allocate a separate mutable slot",
                )));
            }
        }
        if st.writers.len() > 1 {
            // Multiple distinct writers to the same state slot violate exclusive write ownership
            // unless deduplicated to a single owner.
            let unique_writers: BTreeSet<&str> = st.writers.iter().map(String::as_str).collect();
            if unique_writers.len() > 1 {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StateIncompatible,
                    &digest,
                    Some(st.writers[1].clone()),
                    Some(st.state_id.clone()),
                    "single exclusive writer owner per state slot",
                    format!("concurrent/shared state writers {:?}", st.writers),
                    "assign distinct state slots to distinct writer nodes",
                )));
            }
        }
    }

    // Validate explicit node state references in effects/attrs.
    for node in &spec.nodes {
        let node_is_read_only = node.effects.iter().any(|e| e == "read_only");
        for eff in &node.effects {
            if let Some(sid) = eff.strip_prefix("state_write:") {
                let Some(&s_idx) = state_by_id.get(sid) else {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::StateIncompatible,
                        &digest,
                        Some(node.stable_id.clone()),
                        Some(sid.to_string()),
                        "declared state_id",
                        format!("dangling state_write `{sid}`"),
                        "declare state slot in GraphSpec.states",
                    )));
                };
                if node_is_read_only
                    || !spec.states[s_idx]
                        .writers
                        .iter()
                        .any(|w| w == &node.stable_id)
                {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::StateIncompatible,
                        &digest,
                        Some(node.stable_id.clone()),
                        Some(sid.to_string()),
                        "authorized mutable state writer",
                        format!(
                            "node `{}` lacks write ownership for `{sid}`",
                            node.stable_id
                        ),
                        "grant explicit write ownership in StateSpec.writers and remove read_only",
                    )));
                }
            } else if let Some(sid) = eff
                .strip_prefix("state_read:")
                .or_else(|| eff.strip_prefix("state_ref:"))
            {
                let Some(&s_idx) = state_by_id.get(sid) else {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::StateIncompatible,
                        &digest,
                        Some(node.stable_id.clone()),
                        Some(sid.to_string()),
                        "declared state_id",
                        format!("dangling state_read `{sid}`"),
                        "declare state slot in GraphSpec.states",
                    )));
                };
                let authorized = spec.states[s_idx]
                    .readers
                    .iter()
                    .any(|r| r == &node.stable_id)
                    || spec.states[s_idx]
                        .writers
                        .iter()
                        .any(|w| w == &node.stable_id);
                if !authorized {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::StateIncompatible,
                        &digest,
                        Some(node.stable_id.clone()),
                        Some(sid.to_string()),
                        "authorized state reader",
                        format!(
                            "node `{}` not listed in StateSpec readers/writers",
                            node.stable_id
                        ),
                        "register the node in StateSpec.readers",
                    )));
                }
            }
        }
        if let Some(raw_refs) = node.attrs.get("state_refs") {
            for sid in raw_refs.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if !state_by_id.contains_key(sid) {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::StateIncompatible,
                        &digest,
                        Some(node.stable_id.clone()),
                        Some(sid.to_string()),
                        "declared state_id in GraphSpec.states",
                        format!("dangling state_ref `{sid}`"),
                        "declare referenced state slots in GraphSpec.states",
                    )));
                }
            }
        }
    }

    // 10. Region node/state closure and Repeat/Route bounds.
    for reg in &spec.regions {
        for nid in &reg.node_ids {
            if !node_by_id.contains_key(nid.as_str()) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    &digest,
                    Some(reg.region_id.clone()),
                    Some(nid.clone()),
                    "existing node stable_id in region",
                    format!("dangling region node `{nid}`"),
                    "remove non-existent node IDs from RegionSpec.node_ids",
                )));
            }
        }
        for sid in &reg.state_ids {
            if !state_by_id.contains_key(sid.as_str()) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StateIncompatible,
                    &digest,
                    Some(reg.region_id.clone()),
                    Some(sid.clone()),
                    "existing state_id in region",
                    format!("dangling region state `{sid}`"),
                    "declare all RegionSpec.state_ids in GraphSpec.states",
                )));
            }
        }
        match &reg.kind {
            RegionKind::Repeat {
                min_passes,
                max_passes,
                default_passes,
                allowed_passes,
                varying,
            } => {
                if *min_passes == 0
                    || *default_passes == 0
                    || *min_passes > *max_passes
                    || *default_passes < *min_passes
                    || *default_passes > *max_passes
                    || (!*varying && allowed_passes.len() > 1)
                    || reg.node_ids.is_empty()
                {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::DepthUnsupported,
                        &digest,
                        Some(reg.region_id.clone()),
                        Some("repeat".to_string()),
                        "valid non-empty Repeat region with consistent pass bounds",
                        format!(
                            "nodes={} min={min_passes} default={default_passes} max={max_passes} varying={varying}",
                            reg.node_ids.len()
                        ),
                        "fix Repeat region bounds or allowed_passes metadata",
                    )));
                }
            }
            RegionKind::Route { branches } if branches.is_empty() => {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StateIncompatible,
                    &digest,
                    Some(reg.region_id.clone()),
                    Some("route.branches".to_string()),
                    ">= 1 branch",
                    "0 branches",
                    "declare at least one valid branch in Route region",
                )));
            }
            _ => {}
        }
    }

    Ok(topo_order)
}

/// Verifies that a caller-supplied topological order is a valid topological permutation of `spec.nodes`.
pub fn validate_topological_order(spec: &GraphSpec, topo_order: &[String]) -> CoreResult<()> {
    let digest = spec.semantic_digest();
    if topo_order.len() != spec.nodes.len() {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::GraphCycle,
            &digest,
            None,
            Some("topological_order".to_string()),
            format!("{} node IDs", spec.nodes.len()),
            format!("{} node IDs", topo_order.len()),
            "provide a complete topological order covering every graph node",
        )));
    }
    let mut pos: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, id) in topo_order.iter().enumerate() {
        if pos.insert(id.as_str(), idx).is_some() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::GraphCycle,
                &digest,
                Some(id.clone()),
                Some("topological_order".to_string()),
                "unique node IDs in topological order",
                format!("duplicate `{id}`"),
                "deduplicate topological order entries",
            )));
        }
    }
    let mut value_producer: BTreeMap<&str, &str> = BTreeMap::new();
    for node in &spec.nodes {
        if !pos.contains_key(node.stable_id.as_str()) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                &digest,
                Some(node.stable_id.clone()),
                Some("topological_order".to_string()),
                "node present in topological order",
                format!("missing `{}`", node.stable_id),
                "include every graph node in topological_order",
            )));
        }
        for out in &node.outputs {
            value_producer.insert(out.as_str(), node.stable_id.as_str());
        }
    }
    for node in &spec.nodes {
        let dst_pos = pos[node.stable_id.as_str()];
        for inp in &node.inputs {
            if let Some(&src_id) = value_producer.get(inp.as_str()) {
                let src_pos = pos[src_id];
                if src_pos >= dst_pos {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::GraphCycle,
                        &digest,
                        Some(node.stable_id.clone()),
                        Some(inp.clone()),
                        format!(
                            "producer `{src_id}` ordered before consumer `{}`",
                            node.stable_id
                        ),
                        format!("producer pos {src_pos} >= consumer pos {dst_pos}"),
                        "supply a valid topological order from Kahn's algorithm",
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Classification of a graph splice transformation (D17A).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpliceTransformMode {
    StrictHomologousReinsertion,
    ExplicitAdapterBridge,
    ApproximateReplacement,
}

/// Transform-keyed splice execution manifest binding source/target graphs, port orientation,
/// quantization scale digests, KV state generation, and allowed mutated nodes (D17A/D17B).
#[derive(Clone, Debug, PartialEq)]
pub struct SpliceExecutionManifest {
    pub transform_id: String,
    pub source_graph_digest: String,
    pub target_graph_digest: String,
    pub mode: SpliceTransformMode,
    pub applied_transform_ids: BTreeSet<String>,
    pub allowed_mutated_nodes: BTreeSet<String>,
    pub observed_mutated_nodes: BTreeSet<String>,
    pub expected_port_orientations: BTreeMap<String, String>,
    pub observed_port_orientations: BTreeMap<String, String>,
    pub expected_quant_scale_digests: BTreeMap<String, String>,
    pub observed_quant_scale_digests: BTreeMap<String, String>,
    pub required_kv_generation: u64,
    pub observed_kv_generation: u64,
    pub rollback_source_digest: String,
    pub approx_error_budget: Option<f64>,
}

/// Verified splice execution summary exporting affected subgraph and rollback provenance (D17B).
#[derive(Clone, Debug, PartialEq)]
pub struct SpliceExecutionReport {
    pub transform_id: String,
    pub mode: SpliceTransformMode,
    pub affected_nodes: Vec<String>,
    pub kv_generation_verified: u64,
    pub rollback_source_digest: String,
    pub first_diff_node: Option<String>,
}

/// Validates a [`SpliceExecutionManifest`] fail-closed before executor load/handoff (D17A/D17B).
///
/// Rejects:
/// - duplicate/stacked application of an already-applied `transform_id`;
/// - port orientation / transpose mismatches;
/// - quantization scale digest mismatches;
/// - stale or mismatched KV generation (`observed_kv_generation != required_kv_generation`);
/// - unexpected side-branch node mutations outside `allowed_mutated_nodes`;
/// - `ApproximateReplacement` without an explicit finite positive `approx_error_budget`.
pub fn verify_splice_execution_manifest(
    manifest: &SpliceExecutionManifest,
) -> CoreResult<SpliceExecutionReport> {
    if manifest.transform_id.trim().is_empty()
        || manifest.source_graph_digest.trim().is_empty()
        || manifest.target_graph_digest.trim().is_empty()
        || manifest.rollback_source_digest.trim().is_empty()
    {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            &manifest.target_graph_digest,
            None,
            Some("splice_manifest".to_string()),
            "non-empty transform_id, graph digests, and rollback_source_digest",
            "missing manifest identity field",
            "populate all splice manifest identity and rollback provenance fields",
        )));
    }
    if manifest
        .applied_transform_ids
        .contains(&manifest.transform_id)
    {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::WeightAlias,
            &manifest.target_graph_digest,
            Some(manifest.transform_id.clone()),
            Some("applied_transform_ids".to_string()),
            "transform_id applied at most once",
            format!("duplicate application of `{}`", manifest.transform_id),
            "reject repeated splice transforms so incremental edits never stack",
        )));
    }
    if manifest.observed_kv_generation != manifest.required_kv_generation {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::StateIncompatible,
            &manifest.target_graph_digest,
            Some(manifest.transform_id.clone()),
            Some("kv_generation".to_string()),
            manifest.required_kv_generation.to_string(),
            manifest.observed_kv_generation.to_string(),
            "invalidate or cold-replay stale KV state generation before splice handoff",
        )));
    }
    for (port, exp_orient) in &manifest.expected_port_orientations {
        let obs = manifest
            .observed_port_orientations
            .get(port)
            .map(String::as_str)
            .unwrap_or("<missing>");
        if obs != exp_orient.as_str() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                &manifest.target_graph_digest,
                Some(manifest.transform_id.clone()),
                Some(port.clone()),
                exp_orient,
                obs,
                "align transposed/row-major port orientation before splice execution",
            )));
        }
    }
    for (port, exp_scale) in &manifest.expected_quant_scale_digests {
        let obs = manifest
            .observed_quant_scale_digests
            .get(port)
            .map(String::as_str)
            .unwrap_or("<missing>");
        if obs != exp_scale.as_str() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                &manifest.target_graph_digest,
                Some(manifest.transform_id.clone()),
                Some(port.clone()),
                exp_scale,
                obs,
                "match quantization scale digest across spliced boundary",
            )));
        }
    }
    for node_id in &manifest.observed_mutated_nodes {
        if !manifest.allowed_mutated_nodes.contains(node_id) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                &manifest.target_graph_digest,
                Some(node_id.clone()),
                Some("allowed_mutated_nodes".to_string()),
                "mutation strictly inside allowed_mutated_nodes",
                format!("unexpected side-branch mutation on `{node_id}`"),
                "reject splice that perturbs undeclared side-branch nodes",
            )));
        }
    }
    if manifest.mode == SpliceTransformMode::ApproximateReplacement {
        let valid_budget = manifest
            .approx_error_budget
            .is_some_and(|b| b.is_finite() && b > 0.0);
        if !valid_budget {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                &manifest.target_graph_digest,
                Some(manifest.transform_id.clone()),
                Some("approx_error_budget".to_string()),
                "explicit finite positive approx_error_budget",
                format!("{:?}", manifest.approx_error_budget),
                "declare an explicit error budget and task evidence for approximate replacement",
            )));
        }
    }

    let affected_nodes: Vec<String> = manifest.observed_mutated_nodes.iter().cloned().collect();
    let first_diff_node = affected_nodes.first().cloned();
    Ok(SpliceExecutionReport {
        transform_id: manifest.transform_id.clone(),
        mode: manifest.mode,
        affected_nodes,
        kv_generation_verified: manifest.observed_kv_generation,
        rollback_source_digest: manifest.rollback_source_digest.clone(),
        first_diff_node,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod d17_tests {
    use super::*;

    fn base_manifest() -> SpliceExecutionManifest {
        let mut allowed = BTreeSet::new();
        allowed.insert("layer_6.mlp".to_string());
        let mut observed = BTreeSet::new();
        observed.insert("layer_6.mlp".to_string());
        let mut exp_orient = BTreeMap::new();
        exp_orient.insert("w_down".to_string(), "row_major_out_in".to_string());
        let mut exp_scale = BTreeMap::new();
        exp_scale.insert("w_down".to_string(), "sha256:scale-v1".to_string());
        SpliceExecutionManifest {
            transform_id: "splice.reinsert.layer6.v1".to_string(),
            source_graph_digest: "sha256:src-graph".to_string(),
            target_graph_digest: "sha256:dst-graph".to_string(),
            mode: SpliceTransformMode::StrictHomologousReinsertion,
            applied_transform_ids: BTreeSet::new(),
            allowed_mutated_nodes: allowed,
            observed_mutated_nodes: observed,
            expected_port_orientations: exp_orient.clone(),
            observed_port_orientations: exp_orient,
            expected_quant_scale_digests: exp_scale.clone(),
            observed_quant_scale_digests: exp_scale,
            required_kv_generation: 4,
            observed_kv_generation: 4,
            rollback_source_digest: "sha256:src-graph".to_string(),
            approx_error_budget: None,
        }
    }

    #[test]
    fn d17_splice_manifest_rejects_transpose_scale_duplicate_sidebranch_and_stale_kv_gen() {
        let ok = verify_splice_execution_manifest(&base_manifest()).unwrap();
        assert_eq!(ok.kv_generation_verified, 4);
        assert_eq!(ok.first_diff_node.as_deref(), Some("layer_6.mlp"));

        // 1. Transpose / port orientation mismatch rejected
        let mut m_orient = base_manifest();
        m_orient
            .observed_port_orientations
            .insert("w_down".to_string(), "col_major_transposed".to_string());
        assert!(verify_splice_execution_manifest(&m_orient).is_err());

        // 2. Quant scale mismatch rejected
        let mut m_scale = base_manifest();
        m_scale
            .observed_quant_scale_digests
            .insert("w_down".to_string(), "sha256:scale-wrong".to_string());
        assert!(verify_splice_execution_manifest(&m_scale).is_err());

        // 3. Duplicate / repeated transform application rejected
        let mut m_dup = base_manifest();
        m_dup
            .applied_transform_ids
            .insert("splice.reinsert.layer6.v1".to_string());
        assert!(verify_splice_execution_manifest(&m_dup).is_err());

        // 4. Unexpected side-branch mutation rejected
        let mut m_side = base_manifest();
        m_side
            .observed_mutated_nodes
            .insert("layer_6.attn_side_branch".to_string());
        assert!(verify_splice_execution_manifest(&m_side).is_err());

        // 5. Stale KV generation rejected
        let mut m_kv = base_manifest();
        m_kv.observed_kv_generation = 3;
        assert!(verify_splice_execution_manifest(&m_kv).is_err());

        // 6. Approximate replacement without error budget rejected
        let mut m_approx = base_manifest();
        m_approx.mode = SpliceTransformMode::ApproximateReplacement;
        m_approx.approx_error_budget = None;
        assert!(verify_splice_execution_manifest(&m_approx).is_err());
        m_approx.approx_error_budget = Some(1e-3);
        assert!(verify_splice_execution_manifest(&m_approx).is_ok());
    }
}
