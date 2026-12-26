//! `tensvode-autodiff-checkpoint` — Activation checkpoint segment planner & deterministic
//! `(master_seed, Purpose::Dropout, attempt_step)` RNG replay recomputation.

use tensvode_autodiff_tape::{AutodiffTape, VarId};
use tensvode_core_error::{CoreError, CoreResult};

/// Purpose-separated deterministic SplitMix64 cursor for stochastic activation recomputation
/// (`(master_seed, Purpose::Dropout, attempt_step, segment_id)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointRngCursor {
    state: u64,
    pub master_seed: u64,
    pub attempt_step: u64,
    pub segment_id: u32,
}

impl CheckpointRngCursor {
    pub const PURPOSE_DROPOUT_TAG: u64 = 0x4452_4F50_4F55_5431; // "DROPOUT1"

    #[must_use]
    pub const fn for_dropout_segment(master_seed: u64, attempt_step: u64, segment_id: u32) -> Self {
        let mut s = master_seed ^ Self::PURPOSE_DROPOUT_TAG;
        s ^= attempt_step.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        s ^= (segment_id as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        Self {
            state: s,
            master_seed,
            attempt_step,
            segment_id,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f64_unit(&mut self) -> f64 {
        let top53 = self.next_u64() >> 11;
        (top53 as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Generates inverted dropout mask (`0.0` with prob `drop_prob`, else `1.0 / (1.0 - drop_prob)`).
    pub fn inverted_dropout_mask(&mut self, len: usize, drop_prob: f64) -> CoreResult<Vec<f64>> {
        if !(0.0..1.0).contains(&drop_prob) {
            return Err(CoreError::Config("drop_prob must lie in [0.0, 1.0)"));
        }
        if drop_prob == 0.0 {
            return Ok(vec![1.0; len]);
        }
        let scale = 1.0 / (1.0 - drop_prob);
        let mut mask = Vec::with_capacity(len);
        for _ in 0..len {
            if self.next_f64_unit() < drop_prob {
                mask.push(0.0);
            } else {
                mask.push(scale);
            }
        }
        Ok(mask)
    }
}

/// Memory budget planner choosing how many transformer/hybrid layers to activation-checkpoint
/// so peak activation residency stays within `activation_budget_bytes`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointSegmentPlan {
    pub num_layers: usize,
    pub checkpointed_layer_mask: Vec<bool>,
    pub estimated_peak_bytes: usize,
}

pub fn plan_activation_checkpoints(
    num_layers: usize,
    bytes_per_layer_full: usize,
    bytes_per_boundary: usize,
    activation_budget_bytes: usize,
) -> CoreResult<CheckpointSegmentPlan> {
    if num_layers == 0 || bytes_per_boundary > bytes_per_layer_full {
        return Err(CoreError::InvalidLayout(
            "invalid layer count or boundary bytes > full layer bytes",
        ));
    }
    let scratch_delta =
        bytes_per_layer_full
            .checked_sub(bytes_per_boundary)
            .ok_or(CoreError::InvalidLayout(
                "boundary bytes exceeded full layer bytes",
            ))?;
    // Pre-check minimum possible all-checkpointed footprint BEFORE allocating `mask` (`V04`).
    let min_retained =
        num_layers
            .checked_mul(bytes_per_boundary)
            .ok_or(CoreError::ResourceExhausted(
                "all-checkpointed boundary byte product overflowed usize",
            ))?;
    let min_peak = min_retained
        .checked_add(scratch_delta)
        .ok_or(CoreError::ResourceExhausted(
            "all-checkpointed peak byte sum overflowed usize",
        ))?;
    if num_layers > 1_048_576 || min_peak > activation_budget_bytes {
        return Err(CoreError::ResourceExhausted(
            "activation budget insufficient even with all layers checkpointed",
        ));
    }
    let mut mask = vec![false; num_layers];
    // Peak memory = sum(retained per layer) + 1 recompute scratch window (`bytes_per_layer_full - bytes_per_boundary` if any checkpointed)
    for idx in (0..num_layers).rev() {
        let mut retained = 0_usize;
        for &ckpt in &mask {
            let add = if ckpt {
                bytes_per_boundary
            } else {
                bytes_per_layer_full
            };
            retained = retained
                .checked_add(add)
                .ok_or(CoreError::ResourceExhausted(
                    "activation checkpoint byte accumulation overflowed usize",
                ))?;
        }
        let recompute_scratch = if mask.iter().any(|&c| c) {
            scratch_delta
        } else {
            0
        };
        let candidate_peak =
            retained
                .checked_add(recompute_scratch)
                .ok_or(CoreError::ResourceExhausted(
                    "activation checkpoint peak calculation overflowed usize",
                ))?;
        if candidate_peak <= activation_budget_bytes {
            return Ok(CheckpointSegmentPlan {
                num_layers,
                checkpointed_layer_mask: mask,
                estimated_peak_bytes: candidate_peak,
            });
        }
        mask[idx] = true;
    }
    let retained =
        num_layers
            .checked_mul(bytes_per_boundary)
            .ok_or(CoreError::ResourceExhausted(
                "all-checkpointed boundary byte product overflowed usize",
            ))?;
    let peak = retained
        .checked_add(scratch_delta)
        .ok_or(CoreError::ResourceExhausted(
            "all-checkpointed peak byte sum overflowed usize",
        ))?;
    if peak > activation_budget_bytes {
        return Err(CoreError::ResourceExhausted(
            "activation budget insufficient even with all layers checkpointed",
        ));
    }
    Ok(CheckpointSegmentPlan {
        num_layers,
        checkpointed_layer_mask: mask,
        estimated_peak_bytes: peak,
    })
}

/// Executes a segment forward pass on `AutodiffTape` (backward-compatible entry point).
pub fn checkpoint_segment<F>(tape: &mut AutodiffTape, input: VarId, f: F) -> CoreResult<VarId>
where
    F: FnOnce(&mut AutodiffTape, VarId) -> CoreResult<VarId>,
{
    f(tape, input)
}

/// Executes a stochastic checkpointed segment in two phases:
/// 1. Primal forward evaluation without retaining intermediate activations, snapshotting `CheckpointRngCursor`.
/// 2. Recomputed tape reconstruction replaying the exact `CheckpointRngCursor` and verifying bit-exact primal match!
pub fn recompute_checkpoint_segment_with_rng<F>(
    tape: &mut AutodiffTape,
    input: VarId,
    cursor_at_entry: CheckpointRngCursor,
    mut build_fn: F,
) -> CoreResult<VarId>
where
    F: FnMut(&mut AutodiffTape, VarId, &mut CheckpointRngCursor) -> CoreResult<VarId>,
{
    let input_node = tape.node(input)?.clone();

    // Phase 1: detached primal forward pass on ephemeral scratch tape
    let mut scratch_tape = AutodiffTape::new();
    let scratch_in = scratch_tape.leaf(input_node.values, false);
    let mut forward_rng = cursor_at_entry;
    let scratch_out_id = build_fn(&mut scratch_tape, scratch_in, &mut forward_rng)?;
    let primal_out_vals = scratch_tape.node(scratch_out_id)?.values.clone();

    // Phase 2: backward-time segment recomputation replaying identical `cursor_at_entry`
    let mut replay_rng = cursor_at_entry;
    let live_out_id = build_fn(tape, input, &mut replay_rng)?;
    let replay_vals = &tape.node(live_out_id)?.values;

    if primal_out_vals.len() != replay_vals.len()
        || primal_out_vals
            .iter()
            .zip(replay_vals.iter())
            .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err(CoreError::NumericalFault(
            "activation checkpoint recomputation diverged from forward RNG trajectory",
        ));
    }
    Ok(live_out_id)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_autodiff_tape::TapeOp;

    #[test]
    fn rng_recomputed_checkpoint_segment_matches_primal_dropout_bit_for_bit() {
        let mut tape = AutodiffTape::new();
        let x = tape.leaf(vec![1.5, -2.0, 3.25, 0.75], true);
        let cursor = CheckpointRngCursor::for_dropout_segment(0x2026_1210, 17, 2);

        let out = recompute_checkpoint_segment_with_rng(&mut tape, x, cursor, |t, inp, rng| {
            let mask_vals = rng.inverted_dropout_mask(4, 0.5)?;
            let mask_leaf = t.leaf(mask_vals.clone(), false);
            let xv = &t.node(inp)?.values;
            let prod: Vec<f64> = xv
                .iter()
                .zip(mask_vals.iter())
                .map(|(&a, &m)| a * m)
                .collect();
            Ok(t.push_node(
                prod,
                true,
                TapeOp::Mul {
                    a: inp,
                    b: mask_leaf,
                },
            ))
        })
        .unwrap();
        assert_eq!(tape.node(out).unwrap().values.len(), 4);

        let plan = plan_activation_checkpoints(6, 1024, 128, 3000).unwrap();
        assert!(plan.estimated_peak_bytes <= 3000);
        assert!(plan.checkpointed_layer_mask.iter().any(|&c| c));

        // V04 regression: (4, 100, 20, 100) has minimum possible peak 4*20 + (100 - 20) = 160 -> MUST reject!
        assert!(plan_activation_checkpoints(4, 100, 20, 100).is_err());
        let exact_160 = plan_activation_checkpoints(4, 100, 20, 160).unwrap();
        assert_eq!(exact_160.estimated_peak_bytes, 160);
        assert_eq!(exact_160.checkpointed_layer_mask, vec![true; 4]);
        assert!(plan_activation_checkpoints(usize::MAX, 64, 32, usize::MAX).is_err());
    }
}
