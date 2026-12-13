//! `tensvode-model-state` — Sequence materialized state tracking exact materialized length `M`,
//! per-layer KV tensors, and per-recurrent-layer committed hidden state, enforcing dual-finish invariants.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_kv_core::RecurrentCheckpoint;

/// Mirrors the two terminal boundary classes of the Frontier Token Protocol:
/// - `RunningFrontier`: `L == M + 1` (`frontier` unmaterialized)
/// - `FinishedAtCandidate`: `M == L` (`c_j` already materialized in slot `j`)
/// - `FinishedWithUnmaterializedTail`: `M == L - 1` (`z` terminated without running another forward step!)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterializedTailAlignment {
    RunningFrontier,
    FinishedAtCandidate,
    FinishedWithUnmaterializedTail,
}

#[derive(Clone, Debug)]
pub struct MaterializedModelState {
    pub materialized_len: usize,
    pub gqa_k: Vec<Vec<f32>>,
    pub gqa_v: Vec<Vec<f32>>,
    pub recurrent_h: Vec<Vec<f32>>,
}

impl MaterializedModelState {
    #[must_use]
    pub fn empty(num_gqa_layers: usize, num_recurrent_layers: usize, hidden_dim: usize) -> Self {
        Self {
            materialized_len: 0,
            gqa_k: vec![Vec::new(); num_gqa_layers],
            gqa_v: vec![Vec::new(); num_gqa_layers],
            recurrent_h: vec![vec![0.0_f32; hidden_dim]; num_recurrent_layers],
        }
    }

    /// Verifies that physical KV storage length and logical sequence length `logical_l` match `alignment` (`M == L` vs `M == L - 1`).
    pub fn verify_tail_alignment(
        &self,
        logical_l: usize,
        alignment: MaterializedTailAlignment,
        kv_token_stride: usize,
    ) -> CoreResult<()> {
        let expected_m = match alignment {
            MaterializedTailAlignment::RunningFrontier
            | MaterializedTailAlignment::FinishedWithUnmaterializedTail => {
                logical_l.checked_sub(1).ok_or(CoreError::InvalidLayout(
                    "logical_l must be >= 1 for M = L - 1 state",
                ))?
            }
            MaterializedTailAlignment::FinishedAtCandidate => logical_l,
        };
        if self.materialized_len != expected_m {
            return Err(CoreError::InvalidLayout(
                "MaterializedModelState.materialized_len violates Frontier Protocol M/L alignment",
            ));
        }
        if kv_token_stride > 0 {
            let expected_floats = self.materialized_len.saturating_mul(kv_token_stride);
            for (k_buf, v_buf) in self.gqa_k.iter().zip(self.gqa_v.iter()) {
                if k_buf.len() != expected_floats || v_buf.len() != expected_floats {
                    return Err(CoreError::InvalidLayout(
                        "physical GQA KV buffer length diverged from materialized_len * stride",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Exports an exact-boundary `RecurrentCheckpoint` flattened across all recurrent layers for `kv-radix` / `kv-persist`.
    #[must_use]
    pub fn export_recurrent_checkpoint(&self) -> Option<RecurrentCheckpoint> {
        if self.recurrent_h.is_empty() {
            return None;
        }
        let mut flat = Vec::new();
        for h in &self.recurrent_h {
            flat.extend_from_slice(h);
        }
        Some(RecurrentCheckpoint {
            exact_prefix_len: self.materialized_len,
            hidden_state: flat,
        })
    }

    /// Restores recurrent states from a verified exact-boundary `RecurrentCheckpoint`.
    pub fn restore_recurrent_checkpoint(
        &mut self,
        snap: &RecurrentCheckpoint,
        hidden_dim: usize,
    ) -> CoreResult<()> {
        if snap.exact_prefix_len != self.materialized_len
            || hidden_dim == 0
            || snap.hidden_state.len() != self.recurrent_h.len() * hidden_dim
        {
            return Err(CoreError::InvalidLayout(
                "RecurrentCheckpoint length or hidden dimension mismatch during restore",
            ));
        }
        for (layer_idx, dst) in self.recurrent_h.iter_mut().enumerate() {
            dst.copy_from_slice(
                &snap.hidden_state[layer_idx * hidden_dim..(layer_idx + 1) * hidden_dim],
            );
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn distinguishes_running_and_two_finished_tail_states_and_roundtrips_recurrent_snapshot() {
        let st = MaterializedModelState {
            materialized_len: 3,
            gqa_k: vec![vec![0.5; 3 * 4]],
            gqa_v: vec![vec![0.25; 3 * 4]],
            recurrent_h: vec![vec![1.0, 2.0, 3.0, 4.0]],
        };
        st.verify_tail_alignment(4, MaterializedTailAlignment::RunningFrontier, 4)
            .unwrap();
        st.verify_tail_alignment(
            4,
            MaterializedTailAlignment::FinishedWithUnmaterializedTail,
            4,
        )
        .unwrap();
        assert!(
            st.verify_tail_alignment(4, MaterializedTailAlignment::FinishedAtCandidate, 4)
                .is_err()
        );
        st.verify_tail_alignment(3, MaterializedTailAlignment::FinishedAtCandidate, 4)
            .unwrap();

        let snap = st.export_recurrent_checkpoint().unwrap();
        let mut restored = MaterializedModelState::empty(1, 1, 4);
        restored.materialized_len = 3;
        restored.restore_recurrent_checkpoint(&snap, 4).unwrap();
        assert_eq!(restored.recurrent_h[0], vec![1.0, 2.0, 3.0, 4.0]);
    }
}
