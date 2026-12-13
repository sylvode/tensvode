//! `tensvode-runtime-cancel` — Hierarchical idempotent cooperative cancellation token with
//! parent-to-child propagation and cancel-to-page-reclaim latency tracking.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Debug)]
pub struct CancellationToken {
    inner: Arc<CancelInner>,
}

#[derive(Debug)]
struct CancelInner {
    cancelled: AtomicBool,
    cancelled_at_ns: AtomicU64,
    reclaimed_at_ns: AtomicU64,
    children: Mutex<Vec<CancellationToken>>,
}

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CancellationToken {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(CancelInner {
                cancelled: AtomicBool::new(false),
                cancelled_at_ns: AtomicU64::new(0),
                reclaimed_at_ns: AtomicU64::new(0),
                children: Mutex::new(Vec::new()),
            }),
        }
    }

    /// Creates a child token that automatically cancels whenever `self` is cancelled, while allowing independent child cancellation.
    #[must_use]
    pub fn child_token(&self) -> Self {
        let child = Self::new();
        if self.is_cancelled() {
            let ts = self.inner.cancelled_at_ns.load(Ordering::SeqCst);
            child.cancel(ts);
            return child;
        }
        if let Ok(mut guard) = self.inner.children.lock() {
            if self.is_cancelled() {
                child.cancel(self.inner.cancelled_at_ns.load(Ordering::SeqCst));
            } else {
                guard.push(child.clone());
            }
        }
        child
    }

    /// Idempotently triggers cancellation at `now_ns` (first caller timestamp wins) and cascades to all child tokens.
    pub fn cancel(&self, now_ns: u64) {
        if !self.inner.cancelled.swap(true, Ordering::SeqCst) {
            self.inner.cancelled_at_ns.store(now_ns, Ordering::SeqCst);
            let kids = self
                .inner
                .children
                .lock()
                .map(|mut g| std::mem::take(&mut *g))
                .unwrap_or_default();
            for c in kids {
                c.cancel(now_ns);
            }
        }
    }

    /// Records the monotonic nanosecond timestamp when all staging KV pages & workspace buffers finished zeroization and returned to free pool.
    pub fn mark_resources_reclaimed(&self, reclaimed_ns: u64) {
        let _ = self.inner.reclaimed_at_ns.compare_exchange(
            0,
            reclaimed_ns,
            Ordering::SeqCst,
            Ordering::SeqCst,
        );
    }

    /// Returns measured `reclaimed_ns - cancelled_at_ns` latency once both cancellation and physical zeroization complete.
    #[must_use]
    pub fn cancel_to_reclaim_latency_ns(&self) -> Option<u64> {
        if !self.is_cancelled() {
            return None;
        }
        let c_ns = self.inner.cancelled_at_ns.load(Ordering::SeqCst);
        let r_ns = self.inner.reclaimed_at_ns.load(Ordering::SeqCst);
        if r_ns >= c_ns && r_ns > 0 {
            Some(r_ns - c_ns)
        } else {
            None
        }
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.load(Ordering::SeqCst)
    }

    #[must_use]
    pub fn cancelled_at_ns(&self) -> Option<u64> {
        if self.is_cancelled() {
            Some(self.inner.cancelled_at_ns.load(Ordering::SeqCst))
        } else {
            None
        }
    }

    pub fn check(&self) -> CoreResult<()> {
        if self.is_cancelled() {
            Err(CoreError::Cancelled(
                "request cancelled by caller or disconnect",
            ))
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parent_cancel_propagates_to_children_and_measures_reclaim_latency() {
        let root = CancellationToken::new();
        let child = root.child_token();
        assert!(!child.is_cancelled());

        root.cancel(1_000_000);
        // Second cancel call is idempotent and preserves original timestamp
        root.cancel(9_999_999);
        assert_eq!(root.cancelled_at_ns(), Some(1_000_000));
        assert!(child.is_cancelled());
        assert_eq!(child.cancelled_at_ns(), Some(1_000_000));

        child.mark_resources_reclaimed(1_450_000);
        assert_eq!(child.cancel_to_reclaim_latency_ns(), Some(450_000));
    }
}
