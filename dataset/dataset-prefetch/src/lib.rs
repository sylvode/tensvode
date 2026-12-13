//! `tensvode-dataset-prefetch` — Background bounded-channel batch prefetcher with backpressure
//! whose state is NEVER persisted in checkpoints, rebuilding deterministically from `(seed, epoch, consumed_cursor)`.

use std::collections::VecDeque;
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use tensvode_core_types::TokenId;
use tensvode_dataset_collate::{CollatedBatch, collate_padded_batch};
use tensvode_dataset_core::TokenizedTrainingSample;

#[derive(Debug, Default)]
pub struct BatchPrefetchQueue {
    ready: VecDeque<CollatedBatch>,
    capacity: usize,
}

impl BatchPrefetchQueue {
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            ready: VecDeque::with_capacity(capacity.max(1)),
            capacity: capacity.max(1),
        }
    }

    pub fn try_push(&mut self, batch: CollatedBatch) -> bool {
        if self.ready.len() >= self.capacity {
            return false;
        }
        self.ready.push_back(batch);
        true
    }

    pub fn pop_next(&mut self) -> Option<CollatedBatch> {
        self.ready.pop_front()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.ready.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ready.is_empty()
    }
}

/// Multi-threaded bounded `sync_channel` background prefetcher tracking `consumed_samples_cursor`
/// on the consumer side only: dropping & respawning at `consumed_samples_cursor` yields byte-identical
/// remaining micro-batches!
pub struct CursorRebuildablePrefetcher {
    rx: mpsc::Receiver<CollatedBatch>,
    worker: Option<JoinHandle<()>>,
    consumed_samples_cursor: usize,
    batch_size: usize,
}

impl CursorRebuildablePrefetcher {
    #[must_use]
    pub fn spawn_from_cursor(
        ordered_epoch_samples: Vec<TokenizedTrainingSample>,
        start_cursor: usize,
        batch_size: usize,
        pad_token: TokenId,
        queue_bound: usize,
    ) -> Self {
        let bsz = batch_size.max(1);
        let (tx, rx) = mpsc::sync_channel(queue_bound.max(1));
        let handle = thread::spawn(move || {
            let total = ordered_epoch_samples.len();
            let mut cur = start_cursor.min(total);
            while cur < total {
                let end = (cur + bsz).min(total);
                let collated = collate_padded_batch(&ordered_epoch_samples[cur..end], pad_token);
                if tx.send(collated).is_err() {
                    break;
                }
                cur = end;
            }
        });
        Self {
            rx,
            worker: Some(handle),
            consumed_samples_cursor: start_cursor,
            batch_size: bsz,
        }
    }

    pub fn next_batch(&mut self) -> Option<CollatedBatch> {
        let batch = self.rx.recv().ok()?;
        self.consumed_samples_cursor += batch.batch_size;
        let _ = self.batch_size;
        Some(batch)
    }

    #[must_use]
    pub const fn consumed_samples_cursor(&self) -> usize {
        self.consumed_samples_cursor
    }
}

impl Drop for CursorRebuildablePrefetcher {
    fn drop(&mut self) {
        let (dummy_tx, dummy_rx) = mpsc::sync_channel(1);
        drop(dummy_tx);
        // Drop active receiver first so bounded sender unblocks and exits immediately
        let old_rx = core::mem::replace(&mut self.rx, dummy_rx);
        drop(old_rx);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn background_prefetcher_rebuilds_byte_identically_from_consumed_cursor_without_queue_persistence()
     {
        let corpus: Vec<TokenizedTrainingSample> = (0..10_u64)
            .map(|i| TokenizedTrainingSample {
                sample_id: i,
                input_tokens: vec![TokenId((i as u32) + 1), TokenId((i as u32) + 2)],
                loss_targets: vec![Some((i as usize) + 2), None],
                class_label: (i as usize) % 2,
            })
            .collect();

        // Continuous run through all 5 micro-batches (batch_size = 2)
        let mut full =
            CursorRebuildablePrefetcher::spawn_from_cursor(corpus.clone(), 0, 2, TokenId(0), 2);
        let _b0 = full.next_batch().unwrap();
        let _b1 = full.next_batch().unwrap();
        let ckpt_cursor = full.consumed_samples_cursor();
        assert_eq!(ckpt_cursor, 4);
        let expected_tail: Vec<Vec<TokenId>> =
            core::iter::from_fn(|| full.next_batch().map(|b| b.padded_inputs)).collect();

        // Resumed run rebuilt strictly from `ckpt_cursor = 4` (with queue bound = 1 vs 2)
        let mut resumed =
            CursorRebuildablePrefetcher::spawn_from_cursor(corpus, ckpt_cursor, 2, TokenId(0), 1);
        let actual_tail: Vec<Vec<TokenId>> =
            core::iter::from_fn(|| resumed.next_batch().map(|b| b.padded_inputs)).collect();
        assert_eq!(actual_tail, expected_tail);
        assert_eq!(resumed.consumed_samples_cursor(), 10);
    }
}
