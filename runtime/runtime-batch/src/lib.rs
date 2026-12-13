//! `tensvode-runtime-batch` — Ragged continuous batch builder grouping only task-, model-,
//! adapter-, and layout-compatible sequences into host-validated `RaggedBatchDesc` micro-batches.

use std::collections::BTreeMap;
use tensvode_core_error::CoreResult;
use tensvode_core_shape::RaggedBatchDesc;
use tensvode_core_types::{SeqId, TokenId};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BatchTaskKind {
    CausalPrefillOrDecode,
    BidirectionalClassifyOrEmbed,
    SequenceTag,
    PairwiseRerank,
}

/// Composite compatibility key ensuring incompatible models, tasks, or adapter stacks are never merged into one kernel launch.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BatchCompatibilityKey {
    pub task: BatchTaskKind,
    pub model_version_tag: String,
    pub adapter_stack_hash: u64,
    pub layout_fingerprint: u64,
}

#[derive(Clone, Debug)]
pub struct BatchCandidateItem {
    pub seq_id: SeqId,
    pub compat: BatchCompatibilityKey,
    pub tokens: Vec<TokenId>,
    pub start_position: u32,
}

#[derive(Clone, Debug)]
pub struct PackedIterationBatch {
    pub seq_ids: Vec<SeqId>,
    pub flat_tokens: Vec<TokenId>,
    pub ragged_desc: RaggedBatchDesc,
}

impl PackedIterationBatch {
    pub fn pack(
        batch_version: u64,
        sequences: &[(SeqId, Vec<TokenId>, u32)],
        max_context_window: u32,
    ) -> CoreResult<Self> {
        Self::pack_with_mask(batch_version, sequences, max_context_window, true)
    }

    pub fn pack_with_mask(
        batch_version: u64,
        sequences: &[(SeqId, Vec<TokenId>, u32)],
        max_context_window: u32,
        causal_doc_mask: bool,
    ) -> CoreResult<Self> {
        let mut seq_ids = Vec::with_capacity(sequences.len());
        let mut flat_tokens = Vec::new();
        let mut seq_lengths = Vec::with_capacity(sequences.len());
        let mut seq_start_positions = Vec::with_capacity(sequences.len());

        for (sid, toks, start_pos) in sequences {
            seq_ids.push(*sid);
            flat_tokens.extend_from_slice(toks);
            seq_lengths.push(toks.len() as u32);
            seq_start_positions.push(*start_pos);
        }

        let ragged_desc = RaggedBatchDesc::validate_new(
            batch_version,
            &seq_lengths,
            seq_start_positions,
            max_context_window,
            causal_doc_mask,
        )?;
        Ok(Self {
            seq_ids,
            flat_tokens,
            ragged_desc,
        })
    }
}

/// Partitions heterogeneous candidate items into homogeneous `PackedIterationBatch`es respecting `max_batch_tokens`.
pub fn partition_compatible_batches(
    base_version: u64,
    candidates: Vec<BatchCandidateItem>,
    max_context_window: u32,
    max_batch_tokens: usize,
) -> CoreResult<Vec<(BatchCompatibilityKey, PackedIterationBatch)>> {
    let token_cap = max_batch_tokens.max(1);
    let mut grouped: BTreeMap<BatchCompatibilityKey, Vec<(SeqId, Vec<TokenId>, u32)>> =
        BTreeMap::new();
    for item in candidates {
        grouped.entry(item.compat).or_default().push((
            item.seq_id,
            item.tokens,
            item.start_position,
        ));
    }

    let mut out = Vec::new();
    let mut ver = base_version;
    for (key, items) in grouped {
        let causal = matches!(key.task, BatchTaskKind::CausalPrefillOrDecode);
        let mut cur_slice = Vec::new();
        let mut cur_toks = 0_usize;
        for entry in items {
            let entry_len = entry.1.len();
            if !cur_slice.is_empty() && cur_toks + entry_len > token_cap {
                out.push((
                    key.clone(),
                    PackedIterationBatch::pack_with_mask(
                        ver,
                        &cur_slice,
                        max_context_window,
                        causal,
                    )?,
                ));
                ver += 1;
                cur_slice.clear();
                cur_toks = 0;
            }
            cur_toks += entry_len;
            cur_slice.push(entry);
        }
        if !cur_slice.is_empty() {
            out.push((
                key,
                PackedIterationBatch::pack_with_mask(ver, &cur_slice, max_context_window, causal)?,
            ));
            ver += 1;
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn partitions_incompatible_tasks_and_enforces_token_budget_per_batch() {
        let k_gen = BatchCompatibilityKey {
            task: BatchTaskKind::CausalPrefillOrDecode,
            model_version_tag: "v1".to_string(),
            adapter_stack_hash: 0,
            layout_fingerprint: 1,
        };
        let k_emb = BatchCompatibilityKey {
            task: BatchTaskKind::BidirectionalClassifyOrEmbed,
            model_version_tag: "v1".to_string(),
            adapter_stack_hash: 0,
            layout_fingerprint: 1,
        };
        let items = vec![
            BatchCandidateItem {
                seq_id: SeqId(1),
                compat: k_gen.clone(),
                tokens: vec![TokenId(1), TokenId(2), TokenId(3)],
                start_position: 0,
            },
            BatchCandidateItem {
                seq_id: SeqId(2),
                compat: k_gen,
                tokens: vec![TokenId(4), TokenId(5), TokenId(6)],
                start_position: 10,
            },
            BatchCandidateItem {
                seq_id: SeqId(3),
                compat: k_emb,
                tokens: vec![TokenId(7), TokenId(8)],
                start_position: 0,
            },
        ];
        // With max_batch_tokens = 4, the two 3-token causal sequences split into 2 batches + 1 embed batch = 3 batches!
        let batches = partition_compatible_batches(100, items, 512, 4).unwrap();
        assert_eq!(batches.len(), 3);
    }
}
