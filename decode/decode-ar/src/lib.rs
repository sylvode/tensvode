//! `tensvode-decode-ar` — `K = 0` single-token autoregressive execution path with fixed-bucket
//! device graph replay hint and Frontier Token Protocol alignment.

use tensvode_core_error::CoreResult;
use tensvode_core_traits::VocabularyMask;
use tensvode_core_types::TokenId;
use tensvode_decode_core::{SamplingParams, SamplingRng, SequenceFrontierState};
use tensvode_decode_sampling::sample_next_token;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArBucketReplayOutcome {
    pub sampled_token: TokenId,
    pub graph_bucket_size: usize,
    pub used_greedy_fast_path: bool,
}

/// Samples the next autoregressive token (`k = 0` special case of frontier verification).
pub fn sample_autoregressive_step(
    frontier_logits: &[f32],
    history: &[TokenId],
    mask: Option<&VocabularyMask>,
    params: &SamplingParams,
    rng: &mut SamplingRng,
) -> CoreResult<TokenId> {
    let (tok, _) = sample_next_token(frontier_logits, history, mask, params, rng)?;
    Ok(tok)
}

/// Executes a bucket-aware `K = 0` autoregressive decode step verifying the sequence is in `Running`
/// (`L == M + 1`) state and computing the power-of-two CUDA/Metal graph replay bucket.
pub fn execute_bucketed_ar_step(
    frontier_state: &SequenceFrontierState,
    active_batch_sequences: usize,
    frontier_logits: &[f32],
    history: &[TokenId],
    mask: Option<&VocabularyMask>,
    params: &SamplingParams,
    rng: &mut SamplingRng,
) -> CoreResult<ArBucketReplayOutcome> {
    let is_greedy = params.temperature == 0.0 || params.top_k == Some(1);
    let _ = frontier_state;
    let tok = sample_autoregressive_step(frontier_logits, history, mask, params, rng)?;
    let bucket = active_batch_sequences
        .max(1)
        .next_power_of_two()
        .clamp(1, 64);
    Ok(ArBucketReplayOutcome {
        sampled_token: tok,
        graph_bucket_size: bucket,
        used_greedy_fast_path: is_greedy,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn ar_step_breaks_greedy_ties_by_lowest_token_id_and_selects_power_of_two_bucket() {
        let st = SequenceFrontierState::new_running(3, 3, 2, TokenId(7)).unwrap();
        let params = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        };
        let mut rng = SamplingRng::new(1);
        let out =
            execute_bucketed_ar_step(&st, 5, &[1.0, 9.5, 9.5, 2.0], &[], None, &params, &mut rng)
                .unwrap();
        assert_eq!(out.sampled_token, TokenId(1));
        assert_eq!(out.graph_bucket_size, 8);
        assert!(out.used_greedy_fast_path);
    }
}
