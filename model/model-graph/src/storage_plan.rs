//! Rooted SSA storage planner with device alignment, producer-consumer liveness,
//! and async read-complete event fence enforcement (`A1.04`).

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

use crate::TracedModelGraph;

/// Asynchronous read/copy completion fence bound to a traced tensor lifetime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsyncEventFence {
    pub event_id: u64,
    pub tensor_id: u64,
    pub consumer_stream: String,
    pub issue_step: usize,
    /// Execution step at which the async read/copy completes (`None` = still in flight).
    pub complete_step: Option<usize>,
}

/// Explicit byte-size and alignment contract for a tensor produced in a traced graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorStorageSpec {
    pub tensor_id: u64,
    pub byte_len: usize,
    pub alignment: usize,
}

/// Physical aligned workspace slot assignment for a single traced tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotAllocation {
    pub slot_id: usize,
    pub tensor_id: u64,
    pub byte_offset: usize,
    pub byte_size: usize,
    pub alignment: usize,
    pub live_start_step: usize,
    pub live_end_step: usize,
}

/// Auditable record of a physical buffer slot reuse event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferReuseAudit {
    pub slot_id: usize,
    pub previous_tensor_id: u64,
    pub next_tensor_id: u64,
    pub prev_last_read_or_event_step: usize,
    pub next_alloc_step: usize,
}

/// Complete aligned storage plan with deterministic slot reuse audit trail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlignedStoragePlan {
    pub peak_concurrent_slots: usize,
    pub total_aligned_bytes: usize,
    pub allocations: BTreeMap<u64, SlotAllocation>,
    pub reuse_audits: Vec<BufferReuseAudit>,
}

fn align_up(value: usize, align: usize) -> CoreResult<usize> {
    if align == 0 || !align.is_power_of_two() {
        return Err(CoreError::InvalidLayout(
            "buffer alignment must be a positive power of two",
        ));
    }
    let rem = value % align;
    if rem == 0 {
        Ok(value)
    } else {
        value
            .checked_add(align - rem)
            .ok_or(CoreError::ResourceExhausted("aligned buffer byte overflow"))
    }
}

/// Plans device-aligned physical buffer slots over a rooted SSA DAG while strictly enforcing:
/// - acyclic topological order without forward references or duplicate ValueIds,
/// - explicit non-zero byte sizes for every produced tensor (never defaulting missing sizes to 0),
/// - device alignment for every slot offset and size,
/// - async consumer read-complete event fences before any slot reuse.
pub fn plan_aligned_storage(
    graph: &TracedModelGraph,
    root_inputs: &[u64],
    pinned_outputs: &[u64],
    tensor_specs: &BTreeMap<u64, TensorStorageSpec>,
    fences: &[AsyncEventFence],
    base_alignment: usize,
) -> CoreResult<AlignedStoragePlan> {
    if base_alignment == 0 || !base_alignment.is_power_of_two() {
        return Err(CoreError::InvalidLayout(
            "base device alignment must be a positive power of two",
        ));
    }
    graph.validate_rooted_ssa_dag(root_inputs)?;

    if graph.nodes.is_empty() {
        return Ok(AlignedStoragePlan {
            peak_concurrent_slots: 0,
            total_aligned_bytes: 0,
            allocations: BTreeMap::new(),
            reuse_audits: Vec::new(),
        });
    }

    let mut known_tensors: BTreeSet<u64> = root_inputs.iter().copied().collect();
    let mut def_step: BTreeMap<u64, usize> = BTreeMap::new();
    let mut last_use: BTreeMap<u64, usize> = BTreeMap::new();
    let end_of_graph = graph.nodes.len();

    for (step, node) in graph.nodes.iter().enumerate() {
        known_tensors.insert(node.output);
        def_step.insert(node.output, step);
        last_use.entry(node.output).or_insert(step);
        for &inp in &node.inputs {
            let entry = last_use.entry(inp).or_insert(step);
            if step > *entry {
                *entry = step;
            }
        }

        // Strict non-zero byte size check for every produced tensor.
        let Some(spec) = tensor_specs.get(&node.output) else {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::BudgetExceeded,
                "",
                Some(format!("node.{step}")),
                Some(format!("tensor.{}", node.output)),
                "explicit positive tensor byte size",
                "missing TensorStorageSpec",
                "provide explicit non-zero byte size for every produced tensor before planning",
            )));
        };
        if spec.tensor_id != node.output {
            return Err(CoreError::InvalidLayout(
                "TensorStorageSpec tensor_id mismatch with map key",
            ));
        }
        if spec.byte_len == 0 {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::BudgetExceeded,
                "",
                Some(format!("node.{step}")),
                Some(format!("tensor.{}", node.output)),
                "byte_len > 0",
                "0 bytes",
                "reject zero/unknown byte size tensors during storage planning",
            )));
        }
        if spec.alignment == 0 || !spec.alignment.is_power_of_two() {
            return Err(CoreError::InvalidLayout(
                "TensorStorageSpec alignment must be a positive power of two",
            ));
        }
    }

    for &pin in pinned_outputs {
        if !known_tensors.contains(&pin) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                "",
                None,
                Some(format!("tensor.{pin}")),
                "known tensor ID in graph",
                format!("unknown pinned output tensor {pin}"),
                "pin only declared graph tensors",
            )));
        }
        last_use.insert(pin, end_of_graph);
    }

    for fence in fences {
        if !known_tensors.contains(&fence.tensor_id) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                "",
                None,
                Some(format!("event.{}", fence.event_id)),
                "known tensor ID for AsyncEventFence",
                format!("unknown tensor {}", fence.tensor_id),
                "bind async event fences only to declared graph tensors",
            )));
        }
        if let Some(&d_step) = def_step.get(&fence.tensor_id) {
            if fence.issue_step < d_step {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StateIncompatible,
                    "",
                    Some(format!("event.{}", fence.event_id)),
                    Some(format!("tensor.{}", fence.tensor_id)),
                    format!("issue_step >= producer step {d_step}"),
                    format!("issue_step={}", fence.issue_step),
                    "issue async read events only after producer step completes",
                )));
            }
        }
        match fence.complete_step {
            Some(c_step) if c_step < fence.issue_step => {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StateIncompatible,
                    "",
                    Some(format!("event.{}", fence.event_id)),
                    Some(format!("tensor.{}", fence.tensor_id)),
                    format!("complete_step >= issue_step ({})", fence.issue_step),
                    format!("complete_step={c_step}"),
                    "fix async event fence completion ordering",
                )));
            }
            Some(c_step) => {
                let entry = last_use.entry(fence.tensor_id).or_insert(c_step);
                if c_step > *entry {
                    *entry = c_step;
                }
            }
            None => {
                // Uncompleted async read event keeps buffer pinned past end of graph.
                last_use.insert(fence.tensor_id, usize::MAX);
            }
        }
    }

    // Linear-scan physical slot allocation honoring post-fence reuse only.
    let mut free_slots: Vec<(usize, u64, usize)> = Vec::new(); // (slot_id, prev_tid, prev_end)
    let mut active_slots: Vec<(u64, usize, usize)> = Vec::new(); // (tid, slot_id, end_step)
    let mut tensor_slot: BTreeMap<u64, usize> = BTreeMap::new();
    let mut slot_max_size: BTreeMap<usize, usize> = BTreeMap::new();
    let mut slot_max_align: BTreeMap<usize, usize> = BTreeMap::new();
    let mut reuse_audits: Vec<BufferReuseAudit> = Vec::new();
    let mut next_slot = 0_usize;

    for (step, node) in graph.nodes.iter().enumerate() {
        let tid = node.output;
        let spec = &tensor_specs[&tid];
        let eff_align = spec.alignment.max(base_alignment);
        let eff_size = align_up(spec.byte_len, eff_align)?;

        // Pick a free slot whose previous lifetime ended strictly BEFORE `step`.
        let chosen = if let Some(pos) = free_slots
            .iter()
            .position(|&(_, _, prev_end)| prev_end < step)
        {
            let (slot_id, prev_tid, prev_end) = free_slots.remove(pos);
            reuse_audits.push(BufferReuseAudit {
                slot_id,
                previous_tensor_id: prev_tid,
                next_tensor_id: tid,
                prev_last_read_or_event_step: prev_end,
                next_alloc_step: step,
            });
            slot_id
        } else {
            let s = next_slot;
            next_slot += 1;
            s
        };

        tensor_slot.insert(tid, chosen);
        let max_a = slot_max_align.entry(chosen).or_insert(eff_align);
        if eff_align > *max_a {
            *max_a = eff_align;
        }
        let max_s = slot_max_size.entry(chosen).or_insert(eff_size);
        if eff_size > *max_s {
            *max_s = eff_size;
        }

        let end_step = last_use.get(&tid).copied().unwrap_or(step);
        active_slots.push((tid, chosen, end_step));

        // Release slots whose last consumer & async event fence completed at or before `step`.
        // Note: tensors released at end of `step` become reusable at `step + 1` (`prev_end < next_step`).
        active_slots.retain(|&(active_tid, s, active_end)| {
            if active_end <= step {
                free_slots.push((s, active_tid, active_end));
                false
            } else {
                true
            }
        });
    }

    // Assign device-aligned byte offsets to each physical slot.
    let mut slot_offsets: BTreeMap<usize, (usize, usize, usize)> = BTreeMap::new();
    let mut cursor = 0_usize;
    for slot_id in 0..next_slot {
        let align = slot_max_align[&slot_id];
        let raw_size = slot_max_size[&slot_id];
        let aligned_size = align_up(raw_size, align)?;
        let offset = align_up(cursor, align)?;
        cursor = offset
            .checked_add(aligned_size)
            .ok_or(CoreError::ResourceExhausted(
                "total workspace byte overflow",
            ))?;
        slot_offsets.insert(slot_id, (offset, aligned_size, align));
    }

    let mut allocations = BTreeMap::new();
    for (step, node) in graph.nodes.iter().enumerate() {
        let tid = node.output;
        let slot_id = tensor_slot[&tid];
        let (byte_offset, byte_size, alignment) = slot_offsets[&slot_id];
        let live_end_step = last_use.get(&tid).copied().unwrap_or(step);
        allocations.insert(
            tid,
            SlotAllocation {
                slot_id,
                tensor_id: tid,
                byte_offset,
                byte_size,
                alignment,
                live_start_step: step,
                live_end_step,
            },
        );
    }

    let plan = AlignedStoragePlan {
        peak_concurrent_slots: next_slot,
        total_aligned_bytes: cursor,
        allocations,
        reuse_audits,
    };
    verify_storage_plan_safety(graph, root_inputs, &plan, fences)?;
    Ok(plan)
}

/// Independently verifies that a storage plan satisfies rooted SSA ordering, non-zero aligned
/// byte allocations, and zero premature buffer slot reuse before all consumer & async read events complete.
pub fn verify_storage_plan_safety(
    graph: &TracedModelGraph,
    root_inputs: &[u64],
    plan: &AlignedStoragePlan,
    fences: &[AsyncEventFence],
) -> CoreResult<()> {
    graph.validate_rooted_ssa_dag(root_inputs)?;

    // Recompute authoritative liveness lower bounds from graph edges and async fences.
    let mut def_step: BTreeMap<u64, usize> = BTreeMap::new();
    let mut required_live_end: BTreeMap<u64, usize> = BTreeMap::new();
    for (step, node) in graph.nodes.iter().enumerate() {
        def_step.insert(node.output, step);
        required_live_end.entry(node.output).or_insert(step);
        for &inp in &node.inputs {
            let e = required_live_end.entry(inp).or_insert(step);
            if step > *e {
                *e = step;
            }
        }
    }
    for fence in fences {
        match fence.complete_step {
            Some(c) if c < fence.issue_step => {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StateIncompatible,
                    "",
                    Some(format!("event.{}", fence.event_id)),
                    Some(format!("tensor.{}", fence.tensor_id)),
                    format!("complete_step >= {}", fence.issue_step),
                    c.to_string(),
                    "async read-complete event cannot complete before it was issued",
                )));
            }
            Some(c) => {
                let e = required_live_end.entry(fence.tensor_id).or_insert(c);
                if c > *e {
                    *e = c;
                }
            }
            None => {
                required_live_end.insert(fence.tensor_id, usize::MAX);
            }
        }
    }

    // Group allocations by physical slot and verify strict non-overlapping post-fence reuse.
    let mut by_slot: BTreeMap<usize, Vec<&SlotAllocation>> = BTreeMap::new();
    for (step, node) in graph.nodes.iter().enumerate() {
        let Some(alloc) = plan.allocations.get(&node.output) else {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::BudgetExceeded,
                "",
                Some(format!("node.{step}")),
                Some(format!("tensor.{}", node.output)),
                "SlotAllocation for every produced tensor",
                "missing allocation",
                "allocate storage for every produced graph tensor",
            )));
        };
        if alloc.byte_size == 0 || alloc.alignment == 0 || !alloc.alignment.is_power_of_two() {
            return Err(CoreError::InvalidLayout(
                "slot allocation must have non-zero byte_size and power-of-two alignment",
            ));
        }
        if alloc.byte_offset % alloc.alignment != 0 || alloc.byte_size % alloc.alignment != 0 {
            return Err(CoreError::InvalidLayout(
                "slot allocation offset or byte_size violates device alignment",
            ));
        }
        by_slot.entry(alloc.slot_id).or_default().push(alloc);
    }

    for (slot_id, mut list) in by_slot {
        list.sort_by_key(|a| def_step[&a.tensor_id]);
        for pair in list.windows(2) {
            let prev = pair[0];
            let next = pair[1];
            let prev_req_end = required_live_end[&prev.tensor_id];
            let next_start = def_step[&next.tensor_id];
            if prev_req_end >= next_start {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StateIncompatible,
                    "",
                    Some(format!("slot.{slot_id}")),
                    Some(format!(
                        "tensor.{}->tensor.{}",
                        prev.tensor_id, next.tensor_id
                    )),
                    format!(
                        "slot reuse strictly after read/event completion (step > {prev_req_end})"
                    ),
                    format!(
                        "premature reuse of slot {slot_id} at step {next_start} while tensor {} live until {prev_req_end}",
                        prev.tensor_id
                    ),
                    "wait for all consumer reads and AsyncEventFence completions before reusing slot",
                )));
            }
        }
    }

    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_core::{LogicalOpKind, OpRecorder};

    #[test]
    fn t_a1_04_pos_diamond_dag_value_chain_alignment_and_post_fence_reuse() {
        // Branch-and-merge diamond DAG:
        // root x=1, w1=2, w2=3, wn=4
        // step 0: branch_a (10) = MatMul(1, 2)
        // step 1: branch_b (11) = MatMul(1, 3)
        // step 2: merged   (12) = ElementwiseAdd(10, 11)
        // step 3: normed   (13) = RmsNorm(12, 4)
        // step 4: act      (14) = SwiGLU(13)
        let mut g = TracedModelGraph::new();
        g.record_op(LogicalOpKind::MatMul, &[1, 2], 10).unwrap();
        g.record_op(LogicalOpKind::MatMul, &[1, 3], 11).unwrap();
        g.record_op(LogicalOpKind::ElementwiseAdd, &[10, 11], 12)
            .unwrap();
        g.record_op(LogicalOpKind::RmsNorm, &[12, 4], 13).unwrap();
        g.record_op(LogicalOpKind::SwiGLU, &[13], 14).unwrap();

        let roots = [1_u64, 2, 3, 4];
        let specs = BTreeMap::from([
            (
                10,
                TensorStorageSpec {
                    tensor_id: 10,
                    byte_len: 100,
                    alignment: 64,
                },
            ),
            (
                11,
                TensorStorageSpec {
                    tensor_id: 11,
                    byte_len: 120,
                    alignment: 64,
                },
            ),
            (
                12,
                TensorStorageSpec {
                    tensor_id: 12,
                    byte_len: 200,
                    alignment: 256,
                },
            ),
            (
                13,
                TensorStorageSpec {
                    tensor_id: 13,
                    byte_len: 200,
                    alignment: 64,
                },
            ),
            (
                14,
                TensorStorageSpec {
                    tensor_id: 14,
                    byte_len: 200,
                    alignment: 64,
                },
            ),
        ]);

        // Async DtoH tap read on tensor 10 completes at step 3, preventing reuse at step 3,
        // and permitting reuse at step 4 (`act` tensor 14).
        let fences = vec![AsyncEventFence {
            event_id: 77,
            tensor_id: 10,
            consumer_stream: "dtoh_tap".to_string(),
            issue_step: 2,
            complete_step: Some(3),
        }];

        let plan = plan_aligned_storage(&g, &roots, &[14], &specs, &fences, 64).unwrap();

        // Branches 10 and 11 are simultaneously live -> distinct slots.
        let s10 = plan.allocations[&10].slot_id;
        let s11 = plan.allocations[&11].slot_id;
        let s12 = plan.allocations[&12].slot_id;
        let s13 = plan.allocations[&13].slot_id;
        let s14 = plan.allocations[&14].slot_id;
        assert_ne!(s10, s11);
        assert_ne!(s10, s12);
        assert_ne!(s11, s12);
        // Tensor 10 is held by fence until step 3 -> tensor 13 (step 3) CANNOT reuse s10!
        assert_ne!(s13, s10);
        // Tensor 11 ended at step 2 with no fence -> tensor 13 (step 3) CAN reuse s11!
        assert_eq!(s13, s11);
        // After fence completes at step 3, tensor 14 (step 4) CAN reuse s10 (or s12)!
        assert!(s14 == s10 || s14 == s12);

        // Verify strict device alignment on every slot.
        for alloc in plan.allocations.values() {
            assert_eq!(alloc.byte_offset % alloc.alignment, 0);
            assert_eq!(alloc.byte_size % alloc.alignment, 0);
            assert!(alloc.byte_size >= specs[&alloc.tensor_id].byte_len);
        }
        assert!(plan.allocations[&12].alignment >= 256);
        assert_eq!(plan.allocations[&12].byte_offset % 256, 0);
        assert!(!plan.reuse_audits.is_empty());
        for audit in &plan.reuse_audits {
            assert!(audit.prev_last_read_or_event_step < audit.next_alloc_step);
        }
    }

    #[test]
    fn t_a1_04_neg_rejects_duplicate_id_forward_ref_cycle_missing_bytes_and_premature_reuse() {
        // 1. Duplicate output ValueId.
        let mut g_dup = TracedModelGraph::new();
        g_dup.record_op(LogicalOpKind::MatMul, &[1, 2], 10).unwrap();
        g_dup
            .record_op(LogicalOpKind::RmsNorm, &[10, 3], 10)
            .unwrap();
        assert!(g_dup.plan_static_workspace_slots().is_err());

        // 2. Forward reference (acyclic, but consumer at step 0 reads tensor produced at step 1).
        let mut g_fwd = TracedModelGraph::new();
        g_fwd
            .record_op(LogicalOpKind::RmsNorm, &[11, 3], 12)
            .unwrap();
        g_fwd.record_op(LogicalOpKind::MatMul, &[1, 2], 11).unwrap();
        assert_eq!(
            g_fwd
                .plan_static_workspace_slots()
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::ValueUnknown)
        );
        assert_eq!(
            g_fwd
                .plan_workspace_bytes(
                    &[12],
                    &BTreeMap::new(),
                    &BTreeMap::from([(11, 64), (12, 64)])
                )
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::ValueUnknown)
        );

        // 3. Multi-node cycle.
        let mut g_cyc = TracedModelGraph::new();
        g_cyc
            .record_op(LogicalOpKind::MatMul, &[20, 2], 10)
            .unwrap();
        g_cyc
            .record_op(LogicalOpKind::RmsNorm, &[10, 3], 20)
            .unwrap();
        assert_eq!(
            g_cyc
                .plan_static_workspace_slots()
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::GraphCycle)
        );

        // 4. Missing byte size AND zero byte size rejected (never silently defaulted to 0 B!).
        let mut g_ok = TracedModelGraph::new();
        g_ok.record_op(LogicalOpKind::MatMul, &[1, 2], 10).unwrap();
        g_ok.record_op(LogicalOpKind::RmsNorm, &[10, 3], 11)
            .unwrap();
        g_ok.record_op(LogicalOpKind::SwiGLU, &[11], 12).unwrap();
        assert_eq!(
            g_ok.plan_workspace_bytes(&[12], &BTreeMap::new(), &BTreeMap::from([(10, 64)]))
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BudgetExceeded)
        );
        assert_eq!(
            g_ok.plan_workspace_bytes(
                &[12],
                &BTreeMap::new(),
                &BTreeMap::from([(10, 64), (11, 0), (12, 64)])
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::BudgetExceeded)
        );

        let full_specs = BTreeMap::from([
            (
                10,
                TensorStorageSpec {
                    tensor_id: 10,
                    byte_len: 64,
                    alignment: 64,
                },
            ),
            (
                11,
                TensorStorageSpec {
                    tensor_id: 11,
                    byte_len: 64,
                    alignment: 64,
                },
            ),
            (
                12,
                TensorStorageSpec {
                    tensor_id: 12,
                    byte_len: 64,
                    alignment: 64,
                },
            ),
        ]);
        let missing_specs = BTreeMap::from([(
            10,
            TensorStorageSpec {
                tensor_id: 10,
                byte_len: 64,
                alignment: 64,
            },
        )]);
        assert_eq!(
            plan_aligned_storage(&g_ok, &[1, 2, 3], &[12], &missing_specs, &[], 64)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BudgetExceeded)
        );

        // 5. Premature slot reuse BEFORE async read-complete event finishes is strictly rejected!
        let mut plan_no_fence =
            plan_aligned_storage(&g_ok, &[1, 2, 3], &[12], &full_specs, &[], 64).unwrap();
        // Without a fence, tensor 12 (step 2) reuses tensor 10's slot (last read at step 1).
        assert_eq!(
            plan_no_fence.allocations[&10].slot_id,
            plan_no_fence.allocations[&12].slot_id
        );
        // Adding a fence that completes at step 2 makes that reuse ILLEGAL!
        let blocking_fence = vec![AsyncEventFence {
            event_id: 99,
            tensor_id: 10,
            consumer_stream: "async_copy".to_string(),
            issue_step: 1,
            complete_step: Some(2),
        }];
        assert_eq!(
            verify_storage_plan_safety(&g_ok, &[1, 2, 3], &plan_no_fence, &blocking_fence)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );
        // Uncompleted async fence (`complete_step: None`) ALSO rejects reuse!
        let uncompleted_fence = vec![AsyncEventFence {
            event_id: 100,
            tensor_id: 10,
            consumer_stream: "async_copy".to_string(),
            issue_step: 1,
            complete_step: None,
        }];
        assert_eq!(
            verify_storage_plan_safety(&g_ok, &[1, 2, 3], &plan_no_fence, &uncompleted_fence)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );
        // Force a live-overlap reuse directly (10 and 11 sharing a slot) -> rejected.
        plan_no_fence.allocations.get_mut(&11).unwrap().slot_id =
            plan_no_fence.allocations[&10].slot_id;
        assert_eq!(
            verify_storage_plan_safety(&g_ok, &[1, 2, 3], &plan_no_fence, &[])
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );
    }
}
