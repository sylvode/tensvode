//! `tensvode-decode-commit` — Atomic commit of verified speculative steps under the 3-length
//! (`prompt_len, L, M`) Frontier Token Protocol, slicing exact KV & recurrent state trajectories
//! without speculative pollution.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_decode_core::{FinishReason, SequenceFrontierState};
use tensvode_model_core::StagedForwardOutput;
use tensvode_model_state::MaterializedModelState;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrontierCommitReport {
    pub emitted_tokens: Vec<TokenId>,
    pub next_state: SequenceFrontierState,
    /// 0-based slot in `[frontier_prev, c_1,..., c_k]` whose materialized state was committed (`None` only if `rem_budget == 0`).
    pub committed_slot: Option<usize>,
    /// Number of full pages (`0..M_new`) safe to publish to shared Radix cache.
    pub publishable_pages: usize,
}

/// Pure state-machine transition matching `scripts/oracle.py::frontier_step` 1-to-1.
pub fn transition_frontier_protocol(
    current: SequenceFrontierState,
    draft_tokens: &[TokenId],
    accepted_count: usize,
    final_token_z: TokenId,
    eos_token: Option<TokenId>,
    rem_budget: usize,
    page_size: usize,
) -> CoreResult<FrontierCommitReport> {
    let SequenceFrontierState::Running {
        prompt_len,
        logical_len: l_prev,
        materialized_len: m_prev,
        frontier_token: _,
    } = current
    else {
        return Err(CoreError::InvalidLayout(
            "cannot commit frontier step on already-Finished sequence",
        ));
    };

    if prompt_len == 0 || l_prev != m_prev.saturating_add(1) {
        return Err(CoreError::InvalidLayout(
            "entry state violates prompt_len >= 1 && L == M + 1",
        ));
    }
    if accepted_count > draft_tokens.len() {
        return Err(CoreError::InvalidLayout(
            "accepted_count exceeds draft_tokens.len()",
        ));
    }

    if rem_budget == 0 {
        let finished = SequenceFrontierState::new_finished(
            prompt_len,
            l_prev,
            m_prev,
            FinishReason::MaxNewTokens,
            true,
        )?;
        let pages = finished.publishable_full_pages(page_size);
        return Ok(FrontierCommitReport {
            emitted_tokens: Vec::new(),
            next_state: finished,
            committed_slot: None,
            publishable_pages: pages,
        });
    }

    // Slot 0 materialized `frontier_prev` (so materialized length reaches `l_prev`).
    // Slots `1..=accepted_count` materialized `draft_tokens[0..accepted_count]`.
    let mut out = Vec::with_capacity(accepted_count + 1);
    for (offset, &tok) in draft_tokens[..accepted_count].iter().enumerate() {
        let idx = offset + 1; // 1-based slot index in `[frontier_prev, c_1, ..., c_k]`
        out.push(tok);
        if eos_token == Some(tok) {
            let m_new = l_prev + idx;
            let l_new = l_prev + idx;
            let finished = SequenceFrontierState::new_finished(
                prompt_len,
                l_new,
                m_new,
                FinishReason::Eos,
                false,
            )?;
            let pages = finished.publishable_full_pages(page_size);
            return Ok(FrontierCommitReport {
                emitted_tokens: out,
                next_state: finished,
                committed_slot: Some(idx),
                publishable_pages: pages,
            });
        }
        if out.len() == rem_budget {
            let m_new = l_prev + idx;
            let l_new = l_prev + idx;
            let finished = SequenceFrontierState::new_finished(
                prompt_len,
                l_new,
                m_new,
                FinishReason::MaxNewTokens,
                false,
            )?;
            let pages = finished.publishable_full_pages(page_size);
            return Ok(FrontierCommitReport {
                emitted_tokens: out,
                next_state: finished,
                committed_slot: Some(idx),
                publishable_pages: pages,
            });
        }
    }

    // None of `c_1..c_a` terminated; commit slot `accepted_count` (`M_new = L_prev + accepted_count`)
    // and append unmaterialized correction/bonus token `z` (`L_new = M_new + 1`)!
    out.push(final_token_z);
    let m_new = l_prev + accepted_count;
    let l_new = m_new + 1;

    if eos_token == Some(final_token_z) {
        let finished =
            SequenceFrontierState::new_finished(prompt_len, l_new, m_new, FinishReason::Eos, true)?;
        let pages = finished.publishable_full_pages(page_size);
        return Ok(FrontierCommitReport {
            emitted_tokens: out,
            next_state: finished,
            committed_slot: Some(accepted_count),
            publishable_pages: pages,
        });
    }

    if out.len() == rem_budget {
        let finished = SequenceFrontierState::new_finished(
            prompt_len,
            l_new,
            m_new,
            FinishReason::MaxNewTokens,
            true,
        )?;
        let pages = finished.publishable_full_pages(page_size);
        return Ok(FrontierCommitReport {
            emitted_tokens: out,
            next_state: finished,
            committed_slot: Some(accepted_count),
            publishable_pages: pages,
        });
    }

    let running = SequenceFrontierState::new_running(prompt_len, l_new, m_new, final_token_z)?;
    let pages = running.publishable_full_pages(page_size);
    Ok(FrontierCommitReport {
        emitted_tokens: out,
        next_state: running,
        committed_slot: Some(accepted_count),
        publishable_pages: pages,
    })
}

/// Atomically commits both the Frontier Token Protocol state AND slices the exact KV + recurrent
/// trajectory from `StagedForwardOutput` without mutating rejected draft slots!
#[allow(clippy::too_many_arguments)]
pub fn commit_staged_model_step(
    current_frontier: SequenceFrontierState,
    base_model_state: &MaterializedModelState,
    staged_output: &StagedForwardOutput,
    draft_tokens: &[TokenId],
    accepted_count: usize,
    final_token_z: TokenId,
    eos_token: Option<TokenId>,
    rem_budget: usize,
    page_size: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> CoreResult<(FrontierCommitReport, MaterializedModelState)> {
    let report = transition_frontier_protocol(
        current_frontier,
        draft_tokens,
        accepted_count,
        final_token_z,
        eos_token,
        rem_budget,
        page_size,
    )?;
    let next_mat = match report.committed_slot {
        Some(slot) => {
            staged_output.commit_at_slot(base_model_state, slot, num_kv_heads, head_dim)?
        }
        None => base_model_state.clone(),
    };
    if next_mat.materialized_len != report.next_state.materialized_len() {
        return Err(CoreError::InvalidLayout(
            "committed MaterializedModelState length diverged from SequenceFrontierState.materialized_len",
        ));
    }
    Ok((report, next_mat))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn exhaustive_490_frontier_transitions_and_recurrent_rollback_match_oracle() {
        // Exhaustively verify all 490 combinations from `scripts/oracle.py`!
        let init = SequenceFrontierState::new_running(3, 3, 2, TokenId(5)).unwrap();
        let eos = Some(TokenId(7));
        let page_size = 2_usize;
        let mut rounds = 0_usize;

        for k in 0..4_usize {
            let num_drafts = 1_usize << k;
            for mask in 0..num_drafts {
                let mut draft = Vec::with_capacity(k);
                for bit in 0..k {
                    let tok = if ((mask >> bit) & 1) == 0 {
                        TokenId(1)
                    } else {
                        TokenId(7)
                    };
                    draft.push(tok);
                }
                for a in 0..=k {
                    for &z in &[TokenId(2), TokenId(7)] {
                        for budget in 0..5_usize {
                            let rep = transition_frontier_protocol(
                                init, &draft, a, z, eos, budget, page_size,
                            )
                            .unwrap();
                            assert!(rep.emitted_tokens.len() <= budget);
                            if !rep.emitted_tokens.is_empty() {
                                for &prefix_tok in
                                    &rep.emitted_tokens[..rep.emitted_tokens.len() - 1]
                                {
                                    assert_ne!(
                                        prefix_tok,
                                        TokenId(7),
                                        "EOS leaked past stop point"
                                    );
                                }
                            }
                            let _l1 = rep.next_state.logical_len();
                            let m1 = rep.next_state.materialized_len();
                            // Never publish unmaterialized tail L1 > M1!
                            assert!(rep.publishable_pages * page_size <= m1);

                            match rep.next_state {
                                SequenceFrontierState::Running {
                                    logical_len,
                                    materialized_len,
                                    frontier_token,
                                    ..
                                } => {
                                    assert_eq!(logical_len, materialized_len + 1);
                                    assert_eq!(frontier_token, z);
                                    let mut expected = draft[..a].to_vec();
                                    expected.push(z);
                                    assert_eq!(rep.emitted_tokens, expected);
                                }
                                SequenceFrontierState::Finished {
                                    logical_len,
                                    materialized_len,
                                    unmaterialized_tail,
                                    ..
                                } => {
                                    if budget == 0 {
                                        assert_eq!((logical_len, materialized_len), (3, 2));
                                    } else if !unmaterialized_tail {
                                        assert_eq!(materialized_len, logical_len);
                                    } else {
                                        assert_eq!(materialized_len + 1, logical_len);
                                    }
                                }
                            }
                            rounds += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(rounds, 490);

        // Exact recurrence trace h' = 10*h + t:
        // prompt = [2] -> L=1, M=0, frontier=2, h_0 = 0.
        // Step 1 executes [frontier=2, draft=4] -> trajectory = [10*0+2 = 2, 10*2+4 = 24].
        // Draft [4] is REJECTED (a = 0), correction z = 9!
        let s0 = SequenceFrontierState::new_running(1, 1, 0, TokenId(2)).unwrap();
        let base0 = MaterializedModelState {
            materialized_len: 0,
            gqa_k: vec![vec![]],
            gqa_v: vec![vec![]],
            recurrent_h: vec![vec![0.0]],
        };
        let staged1 = StagedForwardOutput {
            step_len: 2,
            vocab_size: 16,
            lm_logits: vec![0.0; 32],
            final_hidden: vec![0.0; 2],
            staged_gqa_k: vec![vec![2.0, 4.0]],
            staged_gqa_v: vec![vec![2.0, 4.0]],
            staged_recurrent_trajectories: vec![vec![vec![2.0], vec![24.0]]],
        };
        let (rep1, mat1) = commit_staged_model_step(
            s0,
            &base0,
            &staged1,
            &[TokenId(4)],
            0,
            TokenId(9),
            eos,
            5,
            2,
            1,
            1,
        )
        .unwrap();
        assert_eq!(rep1.emitted_tokens, vec![TokenId(9)]);
        assert_eq!(
            rep1.next_state,
            SequenceFrontierState::Running {
                prompt_len: 1,
                logical_len: 2,
                materialized_len: 1,
                frontier_token: TokenId(9),
            }
        );
        // Materialized recurrent state MUST be [2.0] (slot 0), with ZERO pollution from rejected 4 (24.0)!
        assert_eq!(mat1.recurrent_h, vec![vec![2.0]]);
        assert_eq!(mat1.gqa_k, vec![vec![2.0]]);

        // Step 2 consumes frontier=9 -> 10*2 + 9 = 29!
        let staged2 = StagedForwardOutput {
            step_len: 1,
            vocab_size: 16,
            lm_logits: vec![0.0; 16],
            final_hidden: vec![0.0; 1],
            staged_gqa_k: vec![vec![2.0, 9.0]],
            staged_gqa_v: vec![vec![2.0, 9.0]],
            staged_recurrent_trajectories: vec![vec![vec![29.0]]],
        };
        let (_, mat2) = commit_staged_model_step(
            rep1.next_state,
            &mat1,
            &staged2,
            &[],
            0,
            TokenId(3),
            eos,
            4,
            2,
            1,
            1,
        )
        .unwrap();
        assert_eq!(mat2.recurrent_h, vec![vec![29.0]]);
    }
}
