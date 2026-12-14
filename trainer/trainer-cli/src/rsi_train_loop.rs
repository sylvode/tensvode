//! Post-Training v2.1 PT-05: Device-owned TensorKey, linear-ownership GraphTicket (non-Copy,
//! non-Clone), and Single-Step Atomic Transaction (`StepCommitter`, `tv-step-receipt-v1`,
//! Spec §2.3 & §4.2).

use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TensorKey {
    pub backend_id: u16,
    pub device_id: u16,
    pub arena_id: u32,
    pub slot: u32,
    pub generation: u64,
}

/// Linear-ownership backward graph ticket (`Spec §2.3`): intentionally does NOT implement
/// `Copy` or `Clone` so every forward graph can be committed AT MOST ONCE and stale-snapshot
/// commits are rejected before mutating weights or optimizer state.
#[derive(Debug)]
pub struct GraphTicket {
    pub snapshot_id: String,
    pub producer_event: u64,
    pub run_id: String,
    pub graph_id: u64,
}

#[derive(Debug)]
pub struct ObjectiveGraph {
    pub ticket: GraphTicket,
    pub scalar_loss: f64,
    pub grads: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StepReceipt {
    pub schema_version: String,
    pub input_snapshot: String,
    pub output_snapshot: String,
    pub attempt: u64,
    pub committed_step: u64,
    pub denominator: usize,
    pub grad_norm: f64,
    pub committed: bool,
    pub skip_reason: Option<String>,
}

/// Enforces Spec §4.2 single-step transaction:
/// `prepare -> validate snapshot & denominator -> check finiteness -> clip -> commit or rollback`.
#[derive(Clone, Debug)]
pub struct TransactionalStepCommitter {
    pub current_snapshot: String,
    pub committed_step: u64,
    pub attempt: u64,
    pub max_grad_norm: f64,
    pub weights: Vec<f32>,
}

impl TransactionalStepCommitter {
    #[must_use]
    pub fn new(initial_snapshot: &str, weights: Vec<f32>, max_grad_norm: f64) -> Self {
        Self {
            current_snapshot: initial_snapshot.to_string(),
            committed_step: 0,
            attempt: 0,
            max_grad_norm,
            weights,
        }
    }

    /// Consumes `objective` by value (linear `GraphTicket` ownership) and either atomically
    /// advances `(committed_step, current_snapshot, weights)` or leaves ALL state untouched.
    pub fn commit(
        &mut self,
        objective: ObjectiveGraph,
        global_denominator: usize,
        lr: f64,
    ) -> CoreResult<StepReceipt> {
        self.attempt += 1;
        let input_snap = self.current_snapshot.clone();

        if objective.ticket.snapshot_id != self.current_snapshot {
            return Err(CoreError::ArtifactVerify(
                "stale GraphTicket snapshot_id rejected (weights already advanced)",
            ));
        }
        if objective.grads.len() != self.weights.len() {
            return Err(CoreError::InvalidLayout(
                "ObjectiveGraph gradient length mismatch with weights",
            ));
        }
        if global_denominator == 0 {
            return Ok(StepReceipt {
                schema_version: "tv-step-receipt-v1".to_string(),
                input_snapshot: input_snap.clone(),
                output_snapshot: input_snap,
                attempt: self.attempt,
                committed_step: self.committed_step,
                denominator: 0,
                grad_norm: 0.0,
                committed: false,
                skip_reason: Some("zero_effective_denominator".to_string()),
            });
        }
        if !objective.scalar_loss.is_finite() || objective.grads.iter().any(|g| !g.is_finite()) {
            return Ok(StepReceipt {
                schema_version: "tv-step-receipt-v1".to_string(),
                input_snapshot: input_snap.clone(),
                output_snapshot: input_snap,
                attempt: self.attempt,
                committed_step: self.committed_step,
                denominator: global_denominator,
                grad_norm: f64::NAN,
                committed: false,
                skip_reason: Some("non_finite_loss_or_gradient".to_string()),
            });
        }

        let norm_sq: f64 = objective
            .grads
            .iter()
            .map(|&g| {
                let gf = f64::from(g);
                gf * gf
            })
            .sum();
        let grad_norm = norm_sq.sqrt();
        let clip_scale = if self.max_grad_norm > 0.0 && grad_norm > self.max_grad_norm {
            self.max_grad_norm / grad_norm
        } else {
            1.0
        };

        // Spec §4.2: Compute candidate weights out-of-place and validate finiteness BEFORE swap.
        let mut candidate = self.weights.clone();
        for (w, &g) in candidate.iter_mut().zip(objective.grads.iter()) {
            let next_w = f64::from(*w) - lr * (f64::from(g) * clip_scale);
            if !next_w.is_finite() {
                return Ok(StepReceipt {
                    schema_version: "tv-step-receipt-v1".to_string(),
                    input_snapshot: input_snap.clone(),
                    output_snapshot: input_snap,
                    attempt: self.attempt,
                    committed_step: self.committed_step,
                    denominator: global_denominator,
                    grad_norm,
                    committed: false,
                    skip_reason: Some("candidate_weight_overflow_rolled_back".to_string()),
                });
            }
            *w = next_w as f32;
        }

        self.weights = candidate;
        self.committed_step += 1;
        let out_snap = format!("snap-step-{}", self.committed_step);
        self.current_snapshot = out_snap.clone();

        Ok(StepReceipt {
            schema_version: "tv-step-receipt-v1".to_string(),
            input_snapshot: input_snap,
            output_snapshot: out_snap,
            attempt: self.attempt,
            committed_step: self.committed_step,
            denominator: global_denominator,
            grad_norm,
            committed: true,
            skip_reason: None,
        })
    }
}
