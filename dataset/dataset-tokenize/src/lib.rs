//! `tensvode-dataset-tokenize` — Deterministic causal pre-tokenization, multi-document Sequence Packing,
//! and strict intra-document causal Attention Mask construction.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::TokenId;
use tensvode_dataset_core::{SecurityTrainingSample, TokenizedTrainingSample};

pub fn tokenize_for_causal_sft(
    sample: &SecurityTrainingSample,
    tokenizer: &dyn Tokenizer,
    masked_prompt_prefix_tokens: usize,
) -> CoreResult<TokenizedTrainingSample> {
    let enc = tokenizer.encode_bytes(&sample.raw_bytes, None)?;
    let n = enc.tokens.len();
    if n < 2 {
        return Ok(TokenizedTrainingSample {
            sample_id: sample.sample_id,
            input_tokens: enc.tokens,
            loss_targets: vec![None; n],
            class_label: sample.class_label,
        });
    }
    let inputs = enc.tokens[..n - 1].to_vec();
    let mut targets = Vec::with_capacity(n - 1);
    for pos in 0..(n - 1) {
        if pos < masked_prompt_prefix_tokens {
            targets.push(None);
        } else {
            targets.push(Some(enc.tokens[pos + 1].0 as usize));
        }
    }
    Ok(TokenizedTrainingSample {
        sample_id: sample.sample_id,
        input_tokens: inputs,
        loss_targets: targets,
        class_label: sample.class_label,
    })
}

/// Multi-document packed sequence chunk forbidding cross-document attention contamination
/// and resetting RoPE `position_ids` to `0..doc_len` at every sub-document boundary!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedSequenceChunk {
    pub tokens: Vec<TokenId>,
    pub loss_targets: Vec<Option<usize>>,
    /// 0-based sub-document index inside this packed chunk (`doc_ids[q] == doc_ids[k]` required for attention).
    pub doc_ids: Vec<u32>,
    /// Per-token intra-document RoPE relative position (`0..sub_doc_len`).
    pub position_ids: Vec<u32>,
    /// Cumulative sequence lengths `[0, len_0, len_0 + len_1,...]` compatible with `RaggedBatchDesc`.
    pub cu_seqlens: Vec<i32>,
}

impl PackedSequenceChunk {
    /// Intra-document causal attention rule: `k <= q` AND `doc_ids[q] == doc_ids[k]`.
    #[must_use]
    pub fn allows_causal_doc_attention(&self, q_idx: usize, k_idx: usize) -> bool {
        k_idx <= q_idx && q_idx < self.doc_ids.len() && self.doc_ids[q_idx] == self.doc_ids[k_idx]
    }
}

/// Greedily packs tokenized training samples into chunks up to `max_pack_tokens` without splitting
/// short documents unless a single document exceeds `max_pack_tokens`.
pub fn pack_tokenized_sequences(
    samples: &[TokenizedTrainingSample],
    max_pack_tokens: usize,
) -> CoreResult<Vec<PackedSequenceChunk>> {
    if max_pack_tokens == 0 {
        return Err(CoreError::Config("max_pack_tokens must be >= 1"));
    }
    let mut chunks = Vec::new();
    let mut cur_tokens = Vec::new();
    let mut cur_targets = Vec::new();
    let mut cur_docs = Vec::new();
    let mut cur_pos = Vec::new();
    let mut cur_cu = vec![0_i32];
    let mut cur_doc_id = 0_u32;

    let flush = |tokens: &mut Vec<TokenId>,
                 targets: &mut Vec<Option<usize>>,
                 docs: &mut Vec<u32>,
                 pos: &mut Vec<u32>,
                 cu: &mut Vec<i32>,
                 doc_id: &mut u32,
                 out: &mut Vec<PackedSequenceChunk>| {
        if !tokens.is_empty() {
            out.push(PackedSequenceChunk {
                tokens: core::mem::take(tokens),
                loss_targets: core::mem::take(targets),
                doc_ids: core::mem::take(docs),
                position_ids: core::mem::take(pos),
                cu_seqlens: core::mem::replace(cu, vec![0_i32]),
            });
            *doc_id = 0;
        }
    };

    for s in samples {
        if s.input_tokens.is_empty() {
            continue;
        }
        if s.input_tokens.len() != s.loss_targets.len() {
            return Err(CoreError::InvalidLayout(
                "TokenizedTrainingSample input_tokens and loss_targets length mismatch",
            ));
        }
        let slice_len = s.input_tokens.len().min(max_pack_tokens);
        if !cur_tokens.is_empty() && cur_tokens.len() + slice_len > max_pack_tokens {
            flush(
                &mut cur_tokens,
                &mut cur_targets,
                &mut cur_docs,
                &mut cur_pos,
                &mut cur_cu,
                &mut cur_doc_id,
                &mut chunks,
            );
        }
        for i in 0..slice_len {
            cur_tokens.push(s.input_tokens[i]);
            cur_targets.push(s.loss_targets[i]);
            cur_docs.push(cur_doc_id);
            cur_pos.push(i as u32);
        }
        cur_cu.push(cur_tokens.len() as i32);
        cur_doc_id += 1;
    }
    flush(
        &mut cur_tokens,
        &mut cur_targets,
        &mut cur_docs,
        &mut cur_pos,
        &mut cur_cu,
        &mut cur_doc_id,
        &mut chunks,
    );
    Ok(chunks)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn sequence_packing_resets_rope_positions_and_blocks_cross_document_attention() {
        let s1 = TokenizedTrainingSample {
            sample_id: 1,
            input_tokens: vec![TokenId(10), TokenId(11)],
            loss_targets: vec![None, Some(11)],
            class_label: 0,
        };
        let s2 = TokenizedTrainingSample {
            sample_id: 2,
            input_tokens: vec![TokenId(20), TokenId(21), TokenId(22)],
            loss_targets: vec![Some(20), Some(21), Some(22)],
            class_label: 1,
        };
        let packed = pack_tokenized_sequences(&[s1, s2], 8).unwrap();
        assert_eq!(packed.len(), 1);
        let p = &packed[0];
        assert_eq!(p.cu_seqlens, vec![0, 2, 5]);
        assert_eq!(p.position_ids, vec![0, 1, 0, 1, 2]);
        assert!(p.allows_causal_doc_attention(1, 0));
        assert!(p.allows_causal_doc_attention(4, 2));
        // Token 3 (doc 1) MUST NOT attend to token 1 (doc 0)!
        assert!(!p.allows_causal_doc_attention(3, 1));
    }
}
