//! `tensvode-finetune-sft` — Single-turn & multi-turn instruction/assistant response loss masking
//! and security structured-slot supervision weight amplification.

use tensvode_core_error::{CoreError, CoreResult};

#[must_use]
pub fn build_response_only_mask(tokens: &[u32], response_start_idx: usize) -> Vec<Option<usize>> {
    if tokens.len() < 2 {
        return vec![None; tokens.len()];
    }
    (0..tokens.len() - 1)
        .map(|pos| {
            if pos + 1 >= response_start_idx {
                Some(tokens[pos + 1] as usize)
            } else {
                None
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    ToolOutput,
    Assistant,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizedChatTurn {
    pub role: ChatRole,
    pub tokens: Vec<u32>,
}

/// Concatenates multi-turn security analyst conversations (`System -> User -> ToolOutput -> Assistant ->...`)
/// and supervises ONLY `ChatRole::Assistant` target positions while masking System/User/Tool turns!
pub fn build_multiturn_assistant_sft(
    turns: &[TokenizedChatTurn],
) -> CoreResult<(Vec<u32>, Vec<Option<usize>>)> {
    if turns.is_empty() {
        return Err(CoreError::Config("multi-turn SFT requires >= 1 turn"));
    }
    let mut flat_tokens = Vec::new();
    let mut is_assistant_pos = Vec::new();
    for t in turns {
        let supervise = t.role == ChatRole::Assistant;
        for &tok in &t.tokens {
            flat_tokens.push(tok);
            is_assistant_pos.push(supervise);
        }
    }
    if flat_tokens.len() < 2 {
        return Err(CoreError::Config(
            "multi-turn SFT total token count must be >= 2",
        ));
    }
    let inputs = flat_tokens[..flat_tokens.len() - 1].to_vec();
    let targets: Vec<Option<usize>> = (0..flat_tokens.len() - 1)
        .map(|pos| {
            if is_assistant_pos[pos + 1] {
                Some(flat_tokens[pos + 1] as usize)
            } else {
                None
            }
        })
        .collect();
    Ok((inputs, targets))
}

/// Security structured-output slot weighting: assigns `critical_slot_weight` (e.g., `2.5`) to target positions
/// falling inside `[slot_start, slot_end)` spans (such as JSON `"severity":"CRITICAL"` or `"action":"BLOCK"`),
/// `1.0` to regular assistant response tokens, and `0.0` to masked prompt positions.
pub fn build_security_slot_weights(
    targets: &[Option<usize>],
    critical_target_spans: &[(usize, usize)],
    critical_slot_weight: f32,
) -> CoreResult<Vec<f32>> {
    if !critical_slot_weight.is_finite() || critical_slot_weight < 0.0 {
        return Err(CoreError::Config(
            "critical_slot_weight must be finite and non-negative",
        ));
    }
    let mut weights = Vec::with_capacity(targets.len());
    for (pos, tgt) in targets.iter().enumerate() {
        if tgt.is_none() {
            weights.push(0.0);
        } else if critical_target_spans
            .iter()
            .any(|&(s, e)| pos >= s && pos < e)
        {
            weights.push(critical_slot_weight);
        } else {
            weights.push(1.0);
        }
    }
    Ok(weights)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn multiturn_sft_masks_system_user_and_tool_turns_and_boosts_security_decision_slots() {
        let turns = vec![
            TokenizedChatTurn {
                role: ChatRole::System,
                tokens: vec![1, 2],
            },
            TokenizedChatTurn {
                role: ChatRole::User,
                tokens: vec![3, 4],
            },
            TokenizedChatTurn {
                role: ChatRole::Assistant,
                tokens: vec![5, 6],
            },
            TokenizedChatTurn {
                role: ChatRole::ToolOutput,
                tokens: vec![7, 8],
            },
            TokenizedChatTurn {
                role: ChatRole::Assistant,
                tokens: vec![9, 10],
            },
        ];
        let (inp, tgts) = build_multiturn_assistant_sft(&turns).unwrap();
        assert_eq!(inp.len(), 9);
        // Only positions predicting tokens 5, 6 (pos 3, 4) and tokens 9, 10 (pos 7, 8) are supervised!
        assert_eq!(
            tgts,
            vec![
                None,
                None,
                None,
                Some(5),
                Some(6),
                None,
                None,
                Some(9),
                Some(10)
            ]
        );

        let w = build_security_slot_weights(&tgts, &[(7, 9)], 3.0).unwrap();
        assert_eq!(w, vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 3.0, 3.0]);
    }
}
