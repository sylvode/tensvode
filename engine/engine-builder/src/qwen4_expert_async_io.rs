//! Bounded background I/O worker pool overlapping Lookahead Expert Scheduling (`LES`)
//! disk reads for layer `L+1` with Metal/CPU compute for layer `L`.
//!
//! Uses only `std::thread` + `Mutex`/`Condvar` + `ShardedReadHandle` (`pread` on Unix)
//! with zero external dependencies and zero `unsafe` code.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::ShardedReadHandle;

use crate::qwen4_expert_pool::{ExpertKey, ExpertTriplePayload, InFlightSlotTicket};

/// Validated file-range tuple `(shard_idx, abs_file_offset, byte_len)` for one projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectionFileSpan {
    pub shard_idx: usize,
    pub abs_offset: u64,
    pub byte_len: usize,
}

/// Self-contained background disk prefetch job for one MoE expert triple `(gate, up, down)`.
#[derive(Clone, Copy, Debug)]
pub struct AsyncPrefetchJob {
    pub key: ExpertKey,
    pub ticket: InFlightSlotTicket,
    pub gate: ProjectionFileSpan,
    pub up: ProjectionFileSpan,
    pub down: ProjectionFileSpan,
    pub gate_type: u32,
    pub up_type: u32,
    pub down_type: u32,
    pub in_dim: usize,
    pub ffn_dim: usize,
    pub out_dim: usize,
    pub generation: u64,
}

impl AsyncPrefetchJob {
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.gate
            .byte_len
            .saturating_add(self.up.byte_len)
            .saturating_add(self.down.byte_len)
    }
}

/// Result produced by a background I/O worker for one [`AsyncPrefetchJob`].
pub enum AsyncPrefetchOutcome {
    Loaded(ExpertTriplePayload),
    Cancelled,
    Failed(CoreError),
}

/// Completed prefetch record returned to [`crate::ExpertScheduler`] for pool publication.
pub struct CompletedPrefetch {
    pub key: ExpertKey,
    pub ticket: InFlightSlotTicket,
    pub bytes_read: usize,
    pub outcome: AsyncPrefetchOutcome,
}

struct SharedQueueState {
    pending: VecDeque<AsyncPrefetchJob>,
    /// Tracks keys currently queued or actively executing in a worker thread.
    active_keys: BTreeMap<ExpertKey, InFlightSlotTicket>,
    completed: VecDeque<CompletedPrefetch>,
    active_generation: u64,
    shutdown: bool,
}

struct SharedWorkerHub {
    state: Mutex<SharedQueueState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

/// Bounded background I/O worker pool overlapping `L+1` expert reads with `L` compute.
pub struct AsyncExpertPrefetcher {
    hub: Arc<SharedWorkerHub>,
    workers: Vec<JoinHandle<()>>,
    max_queue_depth: usize,
}

impl AsyncExpertPrefetcher {
    /// Spawns `worker_count` (clamped to `1..=4`) background I/O threads sharing `read_handle`.
    pub fn spawn(
        read_handle: ShardedReadHandle,
        worker_count: usize,
        max_queue_depth: usize,
    ) -> CoreResult<Self> {
        let num_workers = worker_count.clamp(1, 4);
        let hub = Arc::new(SharedWorkerHub {
            state: Mutex::new(SharedQueueState {
                pending: VecDeque::new(),
                active_keys: BTreeMap::new(),
                completed: VecDeque::new(),
                active_generation: 1,
                shutdown: false,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(num_workers);
        for idx in 0..num_workers {
            let hub_clone = Arc::clone(&hub);
            let handle_clone = read_handle.clone();
            let join = std::thread::Builder::new()
                .name(format!("tv-les-io-{idx}"))
                .spawn(move || worker_loop(hub_clone, handle_clone))
                .map_err(|e| {
                    CoreError::IoError(format!("failed spawning LES background I/O worker: {e}"))
                })?;
            workers.push(join);
        }

        Ok(Self {
            hub,
            workers,
            max_queue_depth: max_queue_depth.max(1),
        })
    }

    /// Returns the number of jobs currently queued or actively reading in background workers.
    #[must_use]
    pub fn in_flight_count(&self) -> usize {
        self.hub.state.lock().map_or(0, |st| st.active_keys.len())
    }

    /// Returns `true` if `key` is currently queued, reading, or waiting in the completed buffer.
    #[must_use]
    pub fn has_key(&self, key: ExpertKey) -> bool {
        self.hub.state.lock().is_ok_and(|st| {
            st.active_keys.contains_key(&key) || st.completed.iter().any(|c| c.key == key)
        })
    }

    /// Current active cancellation generation.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.hub.state.lock().map_or(1, |st| st.active_generation)
    }

    /// Attempts to enqueue one non-blocking prefetch job. Returns `false` if the queue is full
    /// or the key is already tracked.
    pub fn try_enqueue(&self, mut job: AsyncPrefetchJob) -> bool {
        let Ok(mut st) = self.hub.state.lock() else {
            return false;
        };
        if st.shutdown
            || st.active_keys.len() >= self.max_queue_depth
            || st.active_keys.contains_key(&job.key)
        {
            return false;
        }
        job.generation = st.active_generation;
        st.active_keys.insert(job.key, job.ticket);
        st.pending.push_back(job);
        self.hub.work_cv.notify_one();
        true
    }

    /// Drains all already-completed background prefetches without blocking.
    pub fn drain_completed(&self) -> Vec<CompletedPrefetch> {
        let Ok(mut st) = self.hub.state.lock() else {
            return Vec::new();
        };
        st.completed.drain(..).collect()
    }

    /// If `key` is currently in-flight or already completed in the background queue, waits
    /// strictly until `key` finishes and returns its [`CompletedPrefetch`] so the caller can
    /// promote it directly to demand (`PromotedPrefetch`) with zero duplicate disk I/O.
    pub fn wait_for_key(&self, key: ExpertKey) -> Option<CompletedPrefetch> {
        let Ok(mut st) = self.hub.state.lock() else {
            return None;
        };
        loop {
            if let Some(pos) = st.completed.iter().position(|c| c.key == key) {
                return st.completed.remove(pos);
            }
            if !st.active_keys.contains_key(&key) || st.shutdown {
                return None;
            }
            match self.hub.done_cv.wait(st) {
                Ok(guard) => st = guard,
                Err(_) => return None,
            }
        }
    }

    /// Cancels all queued (not-yet-started) prefetch jobs immediately and waits for any
    /// actively-executing `pread` to finish, returning every completion for pool cleanup.
    pub fn cancel_and_drain_all(&self) -> Vec<CompletedPrefetch> {
        let Ok(mut st) = self.hub.state.lock() else {
            return Vec::new();
        };
        st.active_generation = st.active_generation.wrapping_add(1).max(1);
        while let Some(job) = st.pending.pop_front() {
            st.active_keys.remove(&job.key);
            st.completed.push_back(CompletedPrefetch {
                key: job.key,
                ticket: job.ticket,
                bytes_read: 0,
                outcome: AsyncPrefetchOutcome::Cancelled,
            });
        }
        while !st.active_keys.is_empty() && !st.shutdown {
            match self.hub.done_cv.wait(st) {
                Ok(guard) => st = guard,
                Err(_) => return Vec::new(),
            }
        }
        st.completed.drain(..).collect()
    }
}

impl Drop for AsyncExpertPrefetcher {
    fn drop(&mut self) {
        if let Ok(mut st) = self.hub.state.lock() {
            st.shutdown = true;
            st.active_generation = st.active_generation.wrapping_add(1).max(1);
            st.pending.clear();
            self.hub.work_cv.notify_all();
            self.hub.done_cv.notify_all();
        }
        for join in self.workers.drain(..) {
            let _ = join.join();
        }
    }
}

fn worker_loop(hub: Arc<SharedWorkerHub>, handle: ShardedReadHandle) {
    loop {
        let job = {
            let Ok(mut st) = hub.state.lock() else {
                return;
            };
            loop {
                if st.shutdown {
                    return;
                }
                if let Some(job) = st.pending.pop_front() {
                    break job;
                }
                match hub.work_cv.wait(st) {
                    Ok(guard) => st = guard,
                    Err(_) => return,
                }
            }
        };

        let stale = !hub
            .state
            .lock()
            .is_ok_and(|st| !st.shutdown && job.generation == st.active_generation);

        let completed = if stale {
            CompletedPrefetch {
                key: job.key,
                ticket: job.ticket,
                bytes_read: 0,
                outcome: AsyncPrefetchOutcome::Cancelled,
            }
        } else {
            match execute_job_reads(&handle, &job) {
                Ok(payload) => {
                    let bytes_read = payload.total_bytes();
                    CompletedPrefetch {
                        key: job.key,
                        ticket: job.ticket,
                        bytes_read,
                        outcome: AsyncPrefetchOutcome::Loaded(payload),
                    }
                }
                Err(err) => CompletedPrefetch {
                    key: job.key,
                    ticket: job.ticket,
                    bytes_read: 0,
                    outcome: AsyncPrefetchOutcome::Failed(err),
                },
            }
        };

        if let Ok(mut st) = hub.state.lock() {
            st.active_keys.remove(&job.key);
            st.completed.push_back(completed);
            hub.done_cv.notify_all();
        }
    }
}

fn execute_job_reads(
    handle: &ShardedReadHandle,
    job: &AsyncPrefetchJob,
) -> CoreResult<ExpertTriplePayload> {
    let mut gate = vec![0_u8; job.gate.byte_len];
    let mut up = vec![0_u8; job.up.byte_len];
    let mut down = vec![0_u8; job.down.byte_len];

    handle.read_exact_at_shard(job.gate.shard_idx, job.gate.abs_offset, &mut gate)?;
    handle.read_exact_at_shard(job.up.shard_idx, job.up.abs_offset, &mut up)?;
    handle.read_exact_at_shard(job.down.shard_idx, job.down.abs_offset, &mut down)?;

    Ok(ExpertTriplePayload {
        gate,
        up,
        down,
        gate_type: job.gate_type,
        up_type: job.up_type,
        down_type: job.down_type,
        in_dim: job.in_dim,
        ffn_dim: job.ffn_dim,
        out_dim: job.out_dim,
    })
}
