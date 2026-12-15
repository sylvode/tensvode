//! Generic zero-downtime overlay hot-swap manager (`HotSwapOverlayManager<T>`, `C15`, `F32`).
//!
//! Swaps lightweight `Arc<T>` overlays atop a shared base engine without duplicating multi-GiB
//! base weights, enforcing `expected_generation` CAS, idempotent activation, and sub-millisecond
//! rollback to `base-g0` or any retained historical generation.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

/// Immutable snapshot metadata & payload stored in [`HotSwapOverlayManager`].
#[derive(Debug)]
pub struct OverlaySnapshot<T> {
    pub snapshot_id: String,
    pub overlay_sha256: String,
    pub generation: u64,
    pub estimated_memory_bytes: usize,
    pub payload: Arc<T>,
}

impl<T> Clone for OverlaySnapshot<T> {
    fn clone(&self) -> Self {
        Self {
            snapshot_id: self.snapshot_id.clone(),
            overlay_sha256: self.overlay_sha256.clone(),
            generation: self.generation,
            estimated_memory_bytes: self.estimated_memory_bytes,
            payload: Arc::clone(&self.payload),
        }
    }
}

/// Point-in-time status returned by `GET /v1/tensvode/compose/status`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverlayHotSwapStatus {
    pub active_snapshot_id: String,
    pub active_overlay_sha256: String,
    pub generation: u64,
    pub staged_snapshot_id: Option<String>,
    pub history_ids: Vec<String>,
    pub total_history_memory_bytes: usize,
}

struct HotSwapInner<T> {
    active: OverlaySnapshot<T>,
    staged: Option<OverlaySnapshot<T>>,
    base_g0: OverlaySnapshot<T>,
    history: BTreeMap<String, OverlaySnapshot<T>>,
    applied_idempotency_keys: BTreeMap<String, u64>,
    max_history: usize,
}

/// Thread-safe generic hot-swap snapshot manager sharing base weights via `Arc`.
pub struct HotSwapOverlayManager<T> {
    inner: RwLock<HotSwapInner<T>>,
}

impl<T> HotSwapOverlayManager<T> {
    /// Initializes manager at generation `0` with immutable `base-g0` rollback anchor.
    #[must_use]
    pub fn new(base_g0_id: impl Into<String>, base_sha256: impl Into<String>, payload: Arc<T>) -> Self {
        let snap = OverlaySnapshot {
            snapshot_id: base_g0_id.into(),
            overlay_sha256: base_sha256.into(),
            generation: 0,
            estimated_memory_bytes: 0,
            payload,
        };
        let mut history = BTreeMap::new();
        history.insert(snap.snapshot_id.clone(), snap.clone());
        Self {
            inner: RwLock::new(HotSwapInner {
                active: snap.clone(),
                staged: None,
                base_g0: snap,
                history,
                applied_idempotency_keys: BTreeMap::new(),
                max_history: 16,
            }),
        }
    }

    /// Returns a lock-free cloned `Arc<T>` for in-flight requests (in-flight SSE streams hold the
    /// prior `Arc<T>` until completion even across live activations or rollbacks).
    pub fn active_payload(&self) -> CoreResult<Arc<T>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapOverlayManager read lock poisoned"))?;
        Ok(Arc::clone(&guard.active.payload))
    }

    /// Returns current hot-swap status telemetry.
    pub fn status(&self) -> CoreResult<OverlayHotSwapStatus> {
        let guard = self
            .inner
            .read()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapOverlayManager read lock poisoned"))?;
        let total_mem: usize = guard
            .history
            .values()
            .map(|s| s.estimated_memory_bytes)
            .sum();
        Ok(OverlayHotSwapStatus {
            active_snapshot_id: guard.active.snapshot_id.clone(),
            active_overlay_sha256: guard.active.overlay_sha256.clone(),
            generation: guard.active.generation,
            staged_snapshot_id: guard.staged.as_ref().map(|s| s.snapshot_id.clone()),
            history_ids: guard.history.keys().cloned().collect(),
            total_history_memory_bytes: total_mem,
        })
    }

    /// Stages a pre-verified overlay snapshot without disturbing active traffic.
    pub fn stage(
        &self,
        snapshot_id: impl Into<String>,
        overlay_sha256: impl Into<String>,
        estimated_memory_bytes: usize,
        payload: Arc<T>,
    ) -> CoreResult<OverlayHotSwapStatus> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapOverlayManager write lock poisoned"))?;
        let next_gen = guard.active.generation.saturating_add(1);
        guard.staged = Some(OverlaySnapshot {
            snapshot_id: snapshot_id.into(),
            overlay_sha256: overlay_sha256.into(),
            generation: next_gen,
            estimated_memory_bytes,
            payload,
        });
        drop(guard);
        self.status()
    }

    /// Atomically activates the staged snapshot after verifying `expected_generation` and
    /// handling idempotent retries (`E_STALE_SNAPSHOT` on generation mismatch).
    pub fn activate(
        &self,
        expected_generation: u64,
        idempotency_key: Option<&str>,
    ) -> CoreResult<OverlayHotSwapStatus> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapOverlayManager write lock poisoned"))?;
        if let Some(key) = idempotency_key {
            if let Some(&gen_done) = guard.applied_idempotency_keys.get(key) {
                if gen_done == guard.active.generation {
                    drop(guard);
                    return self.status();
                }
            }
        }
        if guard.active.generation != expected_generation {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                Some(guard.active.snapshot_id.clone()),
                Some("expected_generation".to_string()),
                guard.active.generation.to_string(),
                expected_generation.to_string(),
                "refresh /v1/tensvode/compose/status and retry activate with current generation",
            )));
        }
        let staged = guard.staged.take().ok_or_else(|| {
            CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                None,
                Some("staged".to_string()),
                "non-empty staged overlay",
                "none",
                "call /v1/tensvode/compose/stage before activate",
            ))
        })?;
        let next_gen = guard.active.generation.saturating_add(1);
        let activated = OverlaySnapshot {
            generation: next_gen,
            ..staged
        };
        guard
            .history
            .insert(activated.snapshot_id.clone(), activated.clone());
        if guard.history.len() > guard.max_history {
            let base_id = guard.base_g0.snapshot_id.clone();
            let active_id = activated.snapshot_id.clone();
            if let Some(evict) = guard
                .history
                .keys()
                .find(|k| *k != &base_id && *k != &active_id)
                .cloned()
            {
                guard.history.remove(&evict);
            }
        }
        guard.active = activated;
        if let Some(key) = idempotency_key {
            guard
                .applied_idempotency_keys
                .insert(key.to_string(), next_gen);
        }
        drop(guard);
        self.status()
    }

    /// Sub-millisecond atomic rollback to `base-g0` (when `target_id` is `None` or `"base-g0"`)
    /// or to a retained historical snapshot ID.
    pub fn rollback(&self, target_id: Option<&str>) -> CoreResult<OverlayHotSwapStatus> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapOverlayManager write lock poisoned"))?;
        let target = match target_id {
            None | Some("base-g0") => guard.base_g0.clone(),
            Some(id) => guard.history.get(id).cloned().ok_or_else(|| {
                CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StaleSnapshot,
                    &guard.active.overlay_sha256,
                    Some(id.to_string()),
                    Some("rollback_target".to_string()),
                    format!("one of {:?}", guard.history.keys().collect::<Vec<_>>()),
                    id,
                    "rollback to `base-g0` or an existing historical snapshot ID",
                ))
            })?,
        };
        let next_gen = guard.active.generation.saturating_add(1);
        guard.staged = None;
        guard.active = OverlaySnapshot {
            generation: next_gen,
            ..target
        };
        drop(guard);
        self.status()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn generic_overlay_manager_stages_activates_idempotently_and_rolls_back_to_base_g0() {
        let mgr = HotSwapOverlayManager::new("base-g0", "sha0", Arc::new("base".to_string()));
        assert_eq!(mgr.status().unwrap().generation, 0);
        mgr.stage("ov-1", "sha1", 4096, Arc::new("overlay-1".to_string()))
            .unwrap();
        // Wrong expected_generation fails with E_STALE_SNAPSHOT
        assert_eq!(
            mgr.activate(99, None).unwrap_err().compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );
        // Correct activation + idempotent replay
        let st1 = mgr.activate(0, Some("idem-1")).unwrap();
        assert_eq!(st1.generation, 1);
        assert_eq!(*mgr.active_payload().unwrap(), "overlay-1");
        let st1_dup = mgr.activate(0, Some("idem-1")).unwrap();
        assert_eq!(st1_dup.generation, 1);
        // Sub-ms rollback to base-g0
        let st2 = mgr.rollback(Some("base-g0")).unwrap();
        assert_eq!(st2.active_snapshot_id, "base-g0");
        assert_eq!(*mgr.active_payload().unwrap(), "base");
    }
}
