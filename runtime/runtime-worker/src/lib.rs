//! `tensvode-runtime-worker` — Joinable background worker pool with deterministic shutdown drain
//! and single-owner continuous batching worker with epoch-verified submission receipts.

pub mod batch_worker;
pub use batch_worker::{
    BatchCompletion, BatchExecutionTrace, BatchRowOutcome, BatchStepExecutor, BatchWorkerConfig,
    BatchWorkerRequest, ContinuousBatchWorker, MockBatchExecutor, RequestOutputState,
    RowAttribution, SubmissionReceipt,
};

use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use tensvode_core_error::{CoreError, CoreResult};

type BoxTask = Box<dyn FnOnce() + Send + 'static>;

pub struct RuntimeWorkerPool {
    tx: Mutex<Option<Sender<BoxTask>>>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl RuntimeWorkerPool {
    #[must_use]
    pub fn new(num_workers: usize) -> Self {
        let count = num_workers.max(1);
        let (tx, rx) = mpsc::channel::<BoxTask>();
        let shared_rx = Arc::new(Mutex::new(rx));
        let mut handles = Vec::with_capacity(count);

        for idx in 0..count {
            let rx_clone = Arc::clone(&shared_rx);
            let builder = thread::Builder::new().name(format!("tv-runtime-worker-{idx}"));
            if let Ok(h) = builder.spawn(move || {
                loop {
                    let next_task = {
                        let Ok(guard) = rx_clone.lock() else {
                            break;
                        };
                        guard.recv()
                    };
                    match next_task {
                        Ok(job) => job(),
                        Err(_) => break,
                    }
                }
            }) {
                handles.push(h);
            }
        }

        Self {
            tx: Mutex::new(Some(tx)),
            handles: Mutex::new(handles),
        }
    }

    pub fn submit<F>(&self, f: F) -> CoreResult<()>
    where
        F: FnOnce() + Send + 'static,
    {
        let guard = self
            .tx
            .lock()
            .map_err(|_| CoreError::Cancelled("worker sender mutex poisoned"))?;
        let Some(sender) = guard.as_ref() else {
            return Err(CoreError::Cancelled("worker pool already shut down"));
        };
        sender
            .send(Box::new(f))
            .map_err(|_| CoreError::Cancelled("worker pool channel closed"))
    }

    /// Drops the submission sender and synchronously joins all worker OS threads (`dlclose`-safe).
    pub fn shutdown_and_join(&self) -> CoreResult<usize> {
        {
            let mut tx_guard = self
                .tx
                .lock()
                .map_err(|_| CoreError::Cancelled("worker sender mutex poisoned"))?;
            let _ = tx_guard.take();
        }
        let mut h_guard = self
            .handles
            .lock()
            .map_err(|_| CoreError::Cancelled("worker handle mutex poisoned"))?;
        let cur_id = thread::current().id();
        if h_guard.iter().any(|h| h.thread().id() == cur_id) {
            return Err(CoreError::WouldDeadlock(
                "cannot call shutdown_and_join from inside a runtime worker thread",
            ));
        }
        let drained: Vec<JoinHandle<()>> = h_guard.drain(..).collect();
        let joined_count = drained.len();
        for h in drained {
            let _ = h.join();
        }
        Ok(joined_count)
    }
}

impl Drop for RuntimeWorkerPool {
    fn drop(&mut self) {
        let _ = self.shutdown_and_join();
    }
}
