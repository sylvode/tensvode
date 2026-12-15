//! `tensvode-model-graph` — Lightweight `OpRecorder` execution DAG supporting topological validation,
//! linear-scan static activation buffer reuse planning, and checked single-consumer fusion analysis.

use std::collections::{BTreeMap, BTreeSet};
use tensvode_backend_core::{LogicalOpKind, OpRecorder};
use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordedNode {
    pub op: LogicalOpKind,
    pub inputs: Vec<u64>,
    pub output: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifiedFusionPattern {
    ResidualAddIntoRmsNorm {
        add_node_idx: usize,
        norm_node_idx: usize,
    },
    RmsNormIntoRope {
        norm_node_idx: usize,
        rope_node_idx: usize,
    },
    MatMulIntoSwiGlu {
        matmul_node_idx: usize,
        swiglu_node_idx: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticMemoryPlan {
    pub peak_concurrent_slots: usize,
    pub tensor_to_physical_slot: BTreeMap<u64, usize>,
}

#[derive(Clone, Debug, Default)]
pub struct TracedModelGraph {
    pub nodes: Vec<RecordedNode>,
}

impl OpRecorder for TracedModelGraph {
    fn record_op(
        &mut self,
        op: LogicalOpKind,
        input_ids: &[u64],
        output_id: u64,
    ) -> CoreResult<()> {
        self.nodes.push(RecordedNode {
            op,
            inputs: input_ids.to_vec(),
            output: output_id,
        });
        Ok(())
    }
}

impl TracedModelGraph {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Verifies full acyclic SSA DAG invariants (`F01`/`C02`): rejects self-loops,
    /// multi-node cycles, and duplicate output tensor IDs with `E_GRAPH_CYCLE`.
    pub fn validate_ssa_dag(&self) -> CoreResult<()> {
        let mut producer_of: BTreeMap<u64, usize> = BTreeMap::new();
        for (idx, node) in self.nodes.iter().enumerate() {
            if node.inputs.contains(&node.output) {
                return Err(CoreError::compose(
                    tensvode_core_error::ComposeDiagnostic::new(
                        tensvode_core_error::ComposeErrorCode::GraphCycle,
                        "",
                        Some(format!("node.{idx}")),
                        Some(format!("tensor.{}", node.output)),
                        "acyclic SSA node",
                        format!("self-loop on tensor {}", node.output),
                        "remove circular self-reference in graph",
                    ),
                ));
            }
            if producer_of.insert(node.output, idx).is_some() {
                return Err(CoreError::InvalidLayout(
                    "duplicate output tensor ID violates SSA graph invariant",
                ));
            }
        }

        // Kahn's topological cycle detection across all internal producer->consumer edges.
        let n = self.nodes.len();
        let mut indegree = vec![0_usize; n];
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (dst, node) in self.nodes.iter().enumerate() {
            for &inp in &node.inputs {
                if let Some(&src) = producer_of.get(&inp) {
                    adj[src].push(dst);
                    indegree[dst] += 1;
                }
            }
        }
        let mut queue = std::collections::VecDeque::new();
        for (i, &deg) in indegree.iter().enumerate() {
            if deg == 0 {
                queue.push_back(i);
            }
        }
        let mut visited = 0_usize;
        while let Some(u) = queue.pop_front() {
            visited += 1;
            for &v in &adj[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    queue.push_back(v);
                }
            }
        }
        if visited != n {
            return Err(CoreError::compose(
                tensvode_core_error::ComposeDiagnostic::new(
                    tensvode_core_error::ComposeErrorCode::GraphCycle,
                    "",
                    None,
                    None,
                    format!("{n} acyclic nodes"),
                    format!("cycle involving {} nodes", n - visited),
                    "break cyclic tensor dependencies or model iteration via a Repeat region",
                ),
            ));
        }
        Ok(())
    }

    /// Validates a rooted SSA DAG where every consumed input must come either from `root_inputs`
    /// or from an earlier node's output (rejects undeclared values with `E_VALUE_UNKNOWN`).
    pub fn validate_rooted_ssa_dag(&self, root_inputs: &[u64]) -> CoreResult<()> {
        self.validate_ssa_dag()?;
        let mut available: BTreeSet<u64> = root_inputs.iter().copied().collect();
        for (idx, node) in self.nodes.iter().enumerate() {
            for &inp in &node.inputs {
                if !available.contains(&inp) {
                    return Err(CoreError::compose(
                        tensvode_core_error::ComposeDiagnostic::new(
                            tensvode_core_error::ComposeErrorCode::ValueUnknown,
                            "",
                            Some(format!("node.{idx}")),
                            Some(format!("tensor.{inp}")),
                            "declared root input or prior node output",
                            format!("undeclared/forward tensor {inp}"),
                            "declare external inputs or topologically order producer before consumer",
                        ),
                    ));
                }
            }
            available.insert(node.output);
        }
        Ok(())
    }

    /// Identifies single-consumer adjacent operator pairs safe to fuse without violating intermediate tap/residual reads.
    #[must_use]
    pub fn analyze_checked_fusions(
        &self,
        externally_pinned_outputs: &[u64],
    ) -> Vec<VerifiedFusionPattern> {
        let mut consumer_counts: BTreeMap<u64, usize> = BTreeMap::new();
        for node in &self.nodes {
            for &inp in &node.inputs {
                *consumer_counts.entry(inp).or_insert(0) += 1;
            }
        }
        for &ext in externally_pinned_outputs {
            *consumer_counts.entry(ext).or_insert(0) += 1;
        }

        let mut fusions = Vec::new();
        let mut consumed_idx = BTreeSet::new();
        for idx in 0..self.nodes.len().saturating_sub(1) {
            if consumed_idx.contains(&idx) {
                continue;
            }
            let cur = &self.nodes[idx];
            let next = &self.nodes[idx + 1];
            let single_use = consumer_counts.get(&cur.output).copied().unwrap_or(0) == 1
                && next.inputs.contains(&cur.output);
            if !single_use {
                continue;
            }
            match (cur.op, next.op) {
                (LogicalOpKind::ElementwiseAdd, LogicalOpKind::RmsNorm) => {
                    fusions.push(VerifiedFusionPattern::ResidualAddIntoRmsNorm {
                        add_node_idx: idx,
                        norm_node_idx: idx + 1,
                    });
                    consumed_idx.insert(idx + 1);
                }
                (LogicalOpKind::RmsNorm, LogicalOpKind::RoPE) => {
                    fusions.push(VerifiedFusionPattern::RmsNormIntoRope {
                        norm_node_idx: idx,
                        rope_node_idx: idx + 1,
                    });
                    consumed_idx.insert(idx + 1);
                }
                (LogicalOpKind::MatMul, LogicalOpKind::SwiGLU) => {
                    fusions.push(VerifiedFusionPattern::MatMulIntoSwiGlu {
                        matmul_node_idx: idx,
                        swiglu_node_idx: idx + 1,
                    });
                    consumed_idx.insert(idx + 1);
                }
                _ => {}
            }
        }
        fusions
    }

    /// Linear-scan liveness allocator assigning reusable physical workspace slots to transient intermediate tensors.
    pub fn plan_static_workspace_slots(&self) -> CoreResult<StaticMemoryPlan> {
        let mut pinned = Vec::new();
        if let Some(last) = self.nodes.last() {
            pinned.push(last.output);
        }
        self.plan_static_workspace_slots_with_pins(&pinned, &BTreeMap::new())
    }

    /// Extended liveness planner preserving ALL externally pinned outputs (taps, multiple heads,
    /// backward-retained activations) and cross-stream async DtoH fence lifetimes (`F08` / `C07`).
    pub fn plan_static_workspace_slots_with_pins(
        &self,
        pinned_outputs: &[u64],
        event_fence_steps: &BTreeMap<u64, usize>,
    ) -> CoreResult<StaticMemoryPlan> {
        self.validate_ssa_dag()?;
        if self.nodes.is_empty() {
            return Ok(StaticMemoryPlan {
                peak_concurrent_slots: 0,
                tensor_to_physical_slot: BTreeMap::new(),
            });
        }
        let end_of_graph = self.nodes.len();
        let mut last_use: BTreeMap<u64, usize> = BTreeMap::new();
        for (step, node) in self.nodes.iter().enumerate() {
            last_use.entry(node.output).or_insert(step);
            for &inp in &node.inputs {
                let e = last_use.entry(inp).or_insert(step);
                if step > *e {
                    *e = step;
                }
            }
        }
        for &pin in pinned_outputs {
            last_use.insert(pin, end_of_graph);
        }
        for (&tid, &fence_step) in event_fence_steps {
            let e = last_use.entry(tid).or_insert(fence_step);
            if fence_step > *e {
                *e = fence_step;
            }
        }

        let mut free_slots: Vec<usize> = Vec::new();
        let mut active_slots: Vec<(u64, usize)> = Vec::new();
        let mut mapping: BTreeMap<u64, usize> = BTreeMap::new();
        let mut next_slot = 0_usize;

        for (step, node) in self.nodes.iter().enumerate() {
            let slot = if let Some(reused) = free_slots.pop() {
                reused
            } else {
                let s = next_slot;
                next_slot += 1;
                s
            };
            mapping.insert(node.output, slot);
            active_slots.push((node.output, slot));

            active_slots.retain(|&(tid, s)| {
                let end_step = last_use.get(&tid).copied().unwrap_or(step);
                if end_step <= step {
                    free_slots.push(s);
                    false
                } else {
                    true
                }
            });
        }

        Ok(StaticMemoryPlan {
            peak_concurrent_slots: next_slot,
            tensor_to_physical_slot: mapping,
        })
    }

    /// Computes byte-level peak workspace footprint honoring pinned outputs and event fences (`C07`).
    pub fn plan_workspace_bytes(
        &self,
        pinned_outputs: &[u64],
        event_fence_steps: &BTreeMap<u64, usize>,
        tensor_bytes: &BTreeMap<u64, usize>,
    ) -> CoreResult<(StaticMemoryPlan, usize)> {
        let plan = self.plan_static_workspace_slots_with_pins(pinned_outputs, event_fence_steps)?;
        let mut slot_max_bytes: BTreeMap<usize, usize> = BTreeMap::new();
        for (&tid, &slot) in &plan.tensor_to_physical_slot {
            let bytes = tensor_bytes.get(&tid).copied().unwrap_or(0);
            let entry = slot_max_bytes.entry(slot).or_insert(0);
            if bytes > *entry {
                *entry = bytes;
            }
        }
        let mut total = 0_usize;
        for b in slot_max_bytes.values() {
            total = total
                .checked_add(*b)
                .ok_or(CoreError::ResourceExhausted("workspace byte budget overflow"))?;
        }
        Ok((plan, total))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn finds_single_consumer_fusions_blocks_tapped_nodes_and_reuses_workspace_slots() {
        let mut g = TracedModelGraph::new();
        g.record_op(LogicalOpKind::ElementwiseAdd, &[1, 2], 10)
            .unwrap();
        g.record_op(LogicalOpKind::RmsNorm, &[10, 3], 11).unwrap();
        g.record_op(LogicalOpKind::RoPE, &[11], 12).unwrap();
        g.record_op(LogicalOpKind::MatMul, &[12, 4], 13).unwrap();
        g.record_op(LogicalOpKind::SwiGLU, &[13], 14).unwrap();

        // Untapped: Add->RmsNorm and MatMul->SwiGLU fuse!
        let f_untapped = g.analyze_checked_fusions(&[]);
        assert_eq!(f_untapped.len(), 2);

        // If tensor 10 is pinned by `LayerTapSpec`, Add->RmsNorm MUST NOT fuse away tensor 10, so RmsNorm->RoPE fuses instead!
        let f_tapped = g.analyze_checked_fusions(&[10]);
        assert!(f_tapped.contains(&VerifiedFusionPattern::RmsNormIntoRope {
            norm_node_idx: 1,
            rope_node_idx: 2
        }));

        let mem = g.plan_static_workspace_slots().unwrap();
        assert!(
            mem.peak_concurrent_slots <= 2,
            "peak={}",
            mem.peak_concurrent_slots
        );
    }
}
