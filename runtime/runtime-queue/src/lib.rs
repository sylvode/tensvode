//! `tensvode-runtime-queue` — Priority request queue with starvation-free aging and instant cancel pruning.

use std::collections::VecDeque;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_runtime_cancel::CancellationToken;
use tensvode_runtime_request::GenerateRequest;

#[derive(Debug)]
pub struct QueuedGenerateJob {
    pub request: GenerateRequest,
    pub enqueued_step: u64,
    pub cancel: CancellationToken,
}

#[derive(Debug, Default)]
pub struct PriorityRequestQueue {
    high: VecDeque<QueuedGenerateJob>,
    normal: VecDeque<QueuedGenerateJob>,
    max_depth: usize,
    step_counter: u64,
}

impl PriorityRequestQueue {
    #[must_use]
    pub fn new(max_depth: usize) -> Self {
        Self {
            high: VecDeque::new(),
            normal: VecDeque::new(),
            max_depth,
            step_counter: 0,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.high.len() + self.normal.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn enqueue(
        &mut self,
        request: GenerateRequest,
        cancel: CancellationToken,
    ) -> CoreResult<()> {
        self.prune_cancelled();
        if self.len() >= self.max_depth {
            return Err(CoreError::ResourceExhausted(
                "runtime priority queue depth exceeded",
            ));
        }
        let job = QueuedGenerateJob {
            enqueued_step: self.step_counter,
            request,
            cancel,
        };
        if job.request.priority > 0 {
            self.high.push_back(job);
        } else {
            self.normal.push_back(job);
        }
        Ok(())
    }

    pub fn pop_next(&mut self) -> Option<QueuedGenerateJob> {
        self.step_counter += 1;
        self.prune_cancelled();
        // Starvation-free aging: promote normal job if waiting > 8 scheduling steps
        if let Some(front_norm) = self.normal.front() {
            if self.step_counter.saturating_sub(front_norm.enqueued_step) >= 8 {
                return self.normal.pop_front();
            }
        }
        self.high.pop_front().or_else(|| self.normal.pop_front())
    }

    pub fn prune_cancelled(&mut self) -> usize {
        let before = self.len();
        self.high.retain(|j| !j.cancel.is_cancelled());
        self.normal.retain(|j| !j.cancel.is_cancelled());
        before.saturating_sub(self.len())
    }
}
