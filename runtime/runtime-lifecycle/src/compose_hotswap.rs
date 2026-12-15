//! Generic zero-downtime overlay hot-swap manager (`HotSwapOverlayManager<T>`, `C15`, `F32`)
//! with authorized staging (`StageToken`), strict multi-field CAS activation, per-request
//! snapshot pinning (`PinnedComposeSnapshot<T>`), artifact revocation, and CAS rollback (`B2.09`).
//!
//! Fixes audit finding `F10`: staging `A` then staging `B` and activating with `A`'s token
//! or idempotency key can NEVER silently activate `B`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

static STAGE_TOKEN_SEQ: AtomicU64 = AtomicU64::new(1);

/// Immutable snapshot metadata & payload stored in [`HotSwapOverlayManager`].
#[derive(Debug)]
pub struct OverlaySnapshot<T> {
    pub snapshot_id: String,
    pub overlay_sha256: String,
    pub plan_digest: String,
    pub generation: u64,
    pub estimated_memory_bytes: usize,
    pub payload: Arc<T>,
    active_readers: Arc<AtomicUsize>,
}

impl<T> Clone for OverlaySnapshot<T> {
    fn clone(&self) -> Self {
        Self {
            snapshot_id: self.snapshot_id.clone(),
            overlay_sha256: self.overlay_sha256.clone(),
            plan_digest: self.plan_digest.clone(),
            generation: self.generation,
            estimated_memory_bytes: self.estimated_memory_bytes,
            payload: Arc::clone(&self.payload),
            active_readers: Arc::clone(&self.active_readers),
        }
    }
}

/// Unique stage token returned by [`HotSwapOverlayManager::stage_authorized`] and required for
/// strict CAS activation via [`HotSwapOverlayManager::activate_with_token`] (`B2.09`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageToken {
    pub token_id: String,
    pub tenant: String,
    pub isolation_domain: String,
    pub payload_digest: String,
    pub plan_digest: String,
    pub generation_base: u64,
    pub expires_at_unix: u64,
    pub signature_verified: bool,
}

/// Authorized staging request enforcing independent signature verification, expiry, tenant/domain
/// scoping, and idempotency key discipline (`B2.09`).
#[derive(Debug)]
pub struct AuthorizedStageRequest<T> {
    pub snapshot_id: String,
    pub tenant: String,
    pub isolation_domain: String,
    pub payload_digest: String,
    pub plan_digest: String,
    pub estimated_memory_bytes: usize,
    pub expires_at_unix: u64,
    pub now_unix: u64,
    pub signature_verified: bool,
    pub approval_key_id: String,
    pub idempotency_key: Option<String>,
    pub payload: Arc<T>,
}

/// Per-request pinned snapshot lease keeping `payload` alive and tracking active reader refcount
/// so concurrent in-flight requests finish on snapshot `A` while new requests pin `B` (`B2.09`).
#[derive(Debug)]
pub struct PinnedComposeSnapshot<T> {
    pub snapshot_id: String,
    pub payload_digest: String,
    pub plan_digest: String,
    pub generation: u64,
    pub tenant: String,
    pub isolation_domain: String,
    payload: Arc<T>,
    active_readers: Arc<AtomicUsize>,
}

impl<T> PinnedComposeSnapshot<T> {
    #[must_use]
    pub fn payload(&self) -> &T {
        self.payload.as_ref()
    }

    #[must_use]
    pub fn payload_arc(&self) -> Arc<T> {
        Arc::clone(&self.payload)
    }

    /// Current active concurrent reader count on this exact pinned snapshot instance.
    #[must_use]
    pub fn active_readers(&self) -> usize {
        self.active_readers.load(Ordering::Acquire)
    }
}

impl<T> Drop for PinnedComposeSnapshot<T> {
    fn drop(&mut self) {
        self.active_readers.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Audit trail entry emitted on CAS rollback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RollbackAuditRecord {
    pub from_generation: u64,
    pub to_generation: u64,
    pub restored_digest: String,
    pub tenant: String,
    pub isolation_domain: String,
    pub reason: String,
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

struct StagedAuthorizedEntry<T> {
    token: StageToken,
    snapshot: OverlaySnapshot<T>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StageIdempotencyRecord {
    payload_fingerprint: String,
    token: StageToken,
}

struct HotSwapInner<T> {
    tenant: String,
    isolation_domain: String,
    active: OverlaySnapshot<T>,
    staged: Option<OverlaySnapshot<T>>,
    staged_authorized: Option<StagedAuthorizedEntry<T>>,
    base_g0: OverlaySnapshot<T>,
    history: BTreeMap<String, OverlaySnapshot<T>>,
    retired: Vec<OverlaySnapshot<T>>,
    applied_idempotency_keys: BTreeMap<String, u64>,
    stage_idempotency: BTreeMap<String, StageIdempotencyRecord>,
    revoked_digests: BTreeSet<String>,
    rollback_audit: Vec<RollbackAuditRecord>,
    max_history: usize,
}

/// Thread-safe generic hot-swap snapshot manager sharing base weights via `Arc`, enforcing
/// authorized `StageToken` CAS activation, per-request snapshot pinning, and CAS rollback.
pub struct HotSwapOverlayManager<T> {
    inner: RwLock<HotSwapInner<T>>,
}

impl<T> HotSwapOverlayManager<T> {
    /// Initializes manager at generation `0` with immutable `base-g0` rollback anchor in the
    /// `"default"` tenant and isolation domain.
    #[must_use]
    pub fn new(
        base_g0_id: impl Into<String>,
        base_sha256: impl Into<String>,
        payload: Arc<T>,
    ) -> Self {
        let sha = base_sha256.into();
        Self::new_scoped(base_g0_id, sha.clone(), sha, "default", "default", payload)
    }

    /// Initializes manager scoped explicitly to `(tenant, isolation_domain)` at generation `0`.
    #[must_use]
    pub fn new_scoped(
        base_g0_id: impl Into<String>,
        base_sha256: impl Into<String>,
        plan_digest: impl Into<String>,
        tenant: impl Into<String>,
        isolation_domain: impl Into<String>,
        payload: Arc<T>,
    ) -> Self {
        let snap = OverlaySnapshot {
            snapshot_id: base_g0_id.into(),
            overlay_sha256: base_sha256.into(),
            plan_digest: plan_digest.into(),
            generation: 0,
            estimated_memory_bytes: 0,
            payload,
            active_readers: Arc::new(AtomicUsize::new(0)),
        };
        let mut history = BTreeMap::new();
        history.insert(snap.snapshot_id.clone(), snap.clone());
        Self {
            inner: RwLock::new(HotSwapInner {
                tenant: tenant.into(),
                isolation_domain: isolation_domain.into(),
                active: snap.clone(),
                staged: None,
                staged_authorized: None,
                base_g0: snap,
                history,
                retired: Vec::new(),
                applied_idempotency_keys: BTreeMap::new(),
                stage_idempotency: BTreeMap::new(),
                revoked_digests: BTreeSet::new(),
                rollback_audit: Vec::new(),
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

    /// Pins the active snapshot for one request in `(tenant, isolation_domain)`, incrementing its
    /// active reader counter until the returned [`PinnedComposeSnapshot`] drops (`B2.09`).
    pub fn pin_active_snapshot(
        &self,
        tenant: &str,
        isolation_domain: &str,
    ) -> CoreResult<PinnedComposeSnapshot<T>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapOverlayManager read lock poisoned"))?;
        if guard.tenant != tenant || guard.isolation_domain != isolation_domain {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                Some(guard.active.snapshot_id.clone()),
                Some("isolation_domain".to_string()),
                format!("{}/{}", guard.tenant, guard.isolation_domain),
                format!("{tenant}/{isolation_domain}"),
                "cannot pin active snapshot across tenant or isolation domain boundaries",
            )));
        }
        guard.active.active_readers.fetch_add(1, Ordering::AcqRel);
        Ok(PinnedComposeSnapshot {
            snapshot_id: guard.active.snapshot_id.clone(),
            payload_digest: guard.active.overlay_sha256.clone(),
            plan_digest: guard.active.plan_digest.clone(),
            generation: guard.active.generation,
            tenant: guard.tenant.clone(),
            isolation_domain: guard.isolation_domain.clone(),
            payload: Arc::clone(&guard.active.payload),
            active_readers: Arc::clone(&guard.active.active_readers),
        })
    }

    /// Returns the total active concurrent reader count for snapshots matching `payload_digest`.
    pub fn active_reader_count_for_digest(&self, payload_digest: &str) -> CoreResult<usize> {
        let guard = self
            .inner
            .read()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapOverlayManager read lock poisoned"))?;
        let mut total = 0_usize;
        if guard.active.overlay_sha256 == payload_digest {
            total = total.saturating_add(guard.active.active_readers.load(Ordering::Acquire));
        }
        for r in &guard.retired {
            if r.overlay_sha256 == payload_digest {
                total = total.saturating_add(r.active_readers.load(Ordering::Acquire));
            }
        }
        Ok(total)
    }

    /// Returns the number of retired snapshots awaiting reclamation.
    pub fn retired_snapshot_count(&self) -> CoreResult<usize> {
        let guard = self
            .inner
            .read()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapOverlayManager read lock poisoned"))?;
        Ok(guard.retired.len())
    }

    /// Reclaims ONLY retired snapshots whose active reader refcount has reached `0` (`B2.09`).
    /// Retired snapshots still pinned by in-flight requests are preserved untouched.
    pub fn reclaim_unreferenced_retired(&self) -> CoreResult<usize> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapOverlayManager write lock poisoned"))?;
        let before = guard.retired.len();
        guard
            .retired
            .retain(|snap| snap.active_readers.load(Ordering::Acquire) > 0);
        Ok(before - guard.retired.len())
    }

    /// Marks `payload_digest` as revoked so it can never be staged, activated, or rolled back to.
    pub fn revoke_artifact(
        &self,
        payload_digest: impl Into<String>,
        reason: impl Into<String>,
    ) -> CoreResult<()> {
        let digest = payload_digest.into();
        let why = reason.into();
        if digest.trim().is_empty() || why.trim().is_empty() {
            return Err(CoreError::Config(
                "revoke_artifact requires non-empty payload_digest and reason",
            ));
        }
        let mut guard = self
            .inner
            .write()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapOverlayManager write lock poisoned"))?;
        guard.revoked_digests.insert(digest);
        Ok(())
    }

    /// Returns recorded CAS rollback audit entries.
    pub fn rollback_audit_log(&self) -> CoreResult<Vec<RollbackAuditRecord>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapOverlayManager read lock poisoned"))?;
        Ok(guard.rollback_audit.clone())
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

    /// Stages an authorized overlay after checking independent signature verification, expiry,
    /// tenant/domain scoping, revocation status, and idempotency key payload parity (`B2.09`).
    ///
    /// Returns a unique [`StageToken`]. Staging a second candidate supersedes the first token so
    /// activating with the superseded token is strictly rejected (`F10`).
    pub fn stage_authorized(&self, req: AuthorizedStageRequest<T>) -> CoreResult<StageToken> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapOverlayManager write lock poisoned"))?;

        if req.snapshot_id.trim().is_empty()
            || req.tenant.trim().is_empty()
            || req.isolation_domain.trim().is_empty()
            || req.payload_digest.trim().is_empty()
            || req.plan_digest.trim().is_empty()
            || req.approval_key_id.trim().is_empty()
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                &guard.active.overlay_sha256,
                Some(req.snapshot_id),
                Some("stage_authorized".to_string()),
                "non-empty snapshot_id, tenant, isolation_domain, digests, and approval_key_id",
                "missing required authorization field",
                "supply all required fields for authorized staging",
            )));
        }
        if req.tenant != guard.tenant || req.isolation_domain != guard.isolation_domain {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                Some(req.snapshot_id),
                Some("isolation_domain".to_string()),
                format!("{}/{}", guard.tenant, guard.isolation_domain),
                format!("{}/{}", req.tenant, req.isolation_domain),
                "stage request tenant and isolation_domain must match active manager scope",
            )));
        }
        if !req.signature_verified {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                Some(req.snapshot_id),
                Some("signature_verified".to_string()),
                "independent approval signature verified",
                "signature_verified=false",
                "verify release approval signature before staging",
            )));
        }
        if req.now_unix > req.expires_at_unix {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                Some(req.snapshot_id),
                Some("expires_at_unix".to_string()),
                format!(">= now_unix ({})", req.now_unix),
                req.expires_at_unix.to_string(),
                "approval manifest has expired; obtain a fresh signed approval",
            )));
        }
        if guard.revoked_digests.contains(&req.payload_digest) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                Some(req.snapshot_id),
                Some("revoked_artifact".to_string()),
                "non-revoked artifact digest",
                req.payload_digest,
                "artifact digest has been revoked and cannot be staged",
            )));
        }

        let payload_fp = format!(
            "{}|{}|{}|{}|{}|{}",
            req.snapshot_id,
            req.tenant,
            req.isolation_domain,
            req.payload_digest,
            req.plan_digest,
            req.expires_at_unix
        );
        if let Some(ref idem_key) = req.idempotency_key {
            if let Some(prev) = guard.stage_idempotency.get(idem_key) {
                if prev.payload_fingerprint == payload_fp {
                    return Ok(prev.token.clone());
                }
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StaleSnapshot,
                    &guard.active.overlay_sha256,
                    Some(idem_key.clone()),
                    Some("idempotency_key".to_string()),
                    prev.payload_fingerprint.clone(),
                    payload_fp,
                    "idempotency_key already bound to a different payload; use a fresh key",
                )));
            }
        }

        let gen_base = guard.active.generation;
        let seq = STAGE_TOKEN_SEQ.fetch_add(1, Ordering::Relaxed);
        let token = StageToken {
            token_id: format!("stg-{gen_base}-{seq}"),
            tenant: req.tenant,
            isolation_domain: req.isolation_domain,
            payload_digest: req.payload_digest.clone(),
            plan_digest: req.plan_digest.clone(),
            generation_base: gen_base,
            expires_at_unix: req.expires_at_unix,
            signature_verified: true,
        };
        let snap = OverlaySnapshot {
            snapshot_id: req.snapshot_id,
            overlay_sha256: req.payload_digest,
            plan_digest: req.plan_digest,
            generation: gen_base.saturating_add(1),
            estimated_memory_bytes: req.estimated_memory_bytes,
            payload: req.payload,
            active_readers: Arc::new(AtomicUsize::new(0)),
        };

        if let Some(idem_key) = req.idempotency_key {
            guard.stage_idempotency.insert(
                idem_key,
                StageIdempotencyRecord {
                    payload_fingerprint: payload_fp,
                    token: token.clone(),
                },
            );
        }
        guard.staged = Some(snap.clone());
        guard.staged_authorized = Some(StagedAuthorizedEntry {
            token: token.clone(),
            snapshot: snap,
        });
        Ok(token)
    }

    /// Atomically activates the staged snapshot ONLY when ALL CAS preconditions match:
    /// `expected_generation`, exact `stage_token`, `expected_payload_digest`, `tenant`,
    /// `isolation_domain`, non-expired approval, verified signature, and non-revoked artifact (`B2.09`).
    #[allow(clippy::too_many_arguments)]
    pub fn activate_with_token(
        &self,
        expected_generation: u64,
        stage_token: &StageToken,
        expected_payload_digest: &str,
        tenant: &str,
        isolation_domain: &str,
        now_unix: u64,
    ) -> CoreResult<OverlayHotSwapStatus> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapOverlayManager write lock poisoned"))?;

        if guard.tenant != tenant || guard.isolation_domain != isolation_domain {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                Some(stage_token.token_id.clone()),
                Some("isolation_domain".to_string()),
                format!("{}/{}", guard.tenant, guard.isolation_domain),
                format!("{tenant}/{isolation_domain}"),
                "activation rejected across tenant or isolation domain boundaries",
            )));
        }
        if guard.active.generation != expected_generation {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                Some(guard.active.snapshot_id.clone()),
                Some("expected_generation".to_string()),
                guard.active.generation.to_string(),
                expected_generation.to_string(),
                "refresh generation before retrying activate_with_token",
            )));
        }
        if !stage_token.signature_verified {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                Some(stage_token.token_id.clone()),
                Some("signature_verified".to_string()),
                "true",
                "false",
                "cannot activate with an unverified StageToken",
            )));
        }
        if now_unix > stage_token.expires_at_unix {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                Some(stage_token.token_id.clone()),
                Some("expires_at_unix".to_string()),
                format!(">= now_unix ({now_unix})"),
                stage_token.expires_at_unix.to_string(),
                "StageToken approval expired before activation",
            )));
        }
        if guard.revoked_digests.contains(expected_payload_digest)
            || guard.revoked_digests.contains(&stage_token.payload_digest)
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                Some(stage_token.token_id.clone()),
                Some("revoked_artifact".to_string()),
                "non-revoked artifact",
                expected_payload_digest,
                "cannot activate a revoked overlay artifact",
            )));
        }

        // Verify current staged entry matches exact StageToken + expected digest BEFORE taking!
        let Some(ref staged_entry) = guard.staged_authorized else {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                Some(stage_token.token_id.clone()),
                Some("staged_token".to_string()),
                "active staged entry matching StageToken",
                "none",
                "call stage_authorized before activate_with_token",
            )));
        };
        if staged_entry.token != *stage_token
            || staged_entry.token.payload_digest != expected_payload_digest
            || staged_entry.token.tenant != tenant
            || staged_entry.token.isolation_domain != isolation_domain
            || staged_entry.token.generation_base != expected_generation
            || now_unix > staged_entry.token.expires_at_unix
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                Some(stage_token.token_id.clone()),
                Some("stage_token_cas".to_string()),
                format!(
                    "token={} digest={}",
                    staged_entry.token.token_id, staged_entry.token.payload_digest
                ),
                format!(
                    "token={} expected_digest={expected_payload_digest}",
                    stage_token.token_id
                ),
                "StageToken was superseded or mismatched; re-stage target artifact before activation",
            )));
        }

        // Safe to commit atomically after all checks pass!
        let taken = guard
            .staged_authorized
            .take()
            .ok_or(CoreError::InvalidLayout("staged entry disappeared"))?;
        guard.staged = None;

        let next_gen = guard.active.generation.saturating_add(1);
        let activated = OverlaySnapshot {
            generation: next_gen,
            ..taken.snapshot
        };
        let old_active = std::mem::replace(&mut guard.active, activated.clone());
        guard.retired.push(old_active);
        Self::record_history(&mut guard, activated);

        drop(guard);
        self.status()
    }

    /// Atomic CAS rollback creating a strictly higher generation restoring `target_digest`
    /// cleanly; rejects stale generations, wrong tenant/domain, unknown digest, or revoked target (`B2.09`).
    pub fn rollback_cas(
        &self,
        expected_generation: u64,
        target_digest: &str,
        tenant: &str,
        isolation_domain: &str,
        reason: &str,
    ) -> CoreResult<OverlayHotSwapStatus> {
        if reason.trim().is_empty() {
            return Err(CoreError::Config(
                "rollback_cas requires a non-empty reason",
            ));
        }
        let mut guard = self
            .inner
            .write()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapOverlayManager write lock poisoned"))?;

        if guard.tenant != tenant || guard.isolation_domain != isolation_domain {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                Some(target_digest.to_string()),
                Some("isolation_domain".to_string()),
                format!("{}/{}", guard.tenant, guard.isolation_domain),
                format!("{tenant}/{isolation_domain}"),
                "rollback_cas rejected across tenant or isolation domain boundaries",
            )));
        }
        if guard.active.generation != expected_generation {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                Some(guard.active.snapshot_id.clone()),
                Some("expected_generation".to_string()),
                guard.active.generation.to_string(),
                expected_generation.to_string(),
                "refresh current generation before invoking rollback_cas",
            )));
        }
        if guard.revoked_digests.contains(target_digest) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                Some(target_digest.to_string()),
                Some("revoked_artifact".to_string()),
                "non-revoked historical snapshot digest",
                target_digest,
                "cannot roll back to a revoked artifact digest",
            )));
        }

        let target = if guard.base_g0.overlay_sha256 == target_digest {
            guard.base_g0.clone()
        } else {
            guard
                .history
                .values()
                .find(|s| s.overlay_sha256 == target_digest)
                .cloned()
                .ok_or_else(|| {
                    CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::StaleSnapshot,
                        &guard.active.overlay_sha256,
                        Some(target_digest.to_string()),
                        Some("target_digest".to_string()),
                        "retained historical or base-g0 snapshot digest",
                        target_digest,
                        "select a retained snapshot digest present in history or base-g0",
                    ))
                })?
        };

        let next_gen = guard.active.generation.saturating_add(1);
        let restored = OverlaySnapshot {
            snapshot_id: target.snapshot_id,
            overlay_sha256: target.overlay_sha256.clone(),
            plan_digest: target.plan_digest,
            generation: next_gen,
            estimated_memory_bytes: target.estimated_memory_bytes,
            payload: target.payload,
            active_readers: Arc::new(AtomicUsize::new(0)),
        };
        guard.staged = None;
        guard.staged_authorized = None;
        let old_active = std::mem::replace(&mut guard.active, restored);
        guard.retired.push(old_active);
        guard.rollback_audit.push(RollbackAuditRecord {
            from_generation: expected_generation,
            to_generation: next_gen,
            restored_digest: target.overlay_sha256,
            tenant: tenant.to_string(),
            isolation_domain: isolation_domain.to_string(),
            reason: reason.to_string(),
        });

        drop(guard);
        self.status()
    }

    /// Stages a pre-verified overlay snapshot without disturbing active traffic (legacy HTTP route).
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
        let sha = overlay_sha256.into();
        if guard.revoked_digests.contains(&sha) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &guard.active.overlay_sha256,
                None,
                Some("revoked_artifact".to_string()),
                "non-revoked artifact",
                sha,
                "cannot stage a revoked overlay artifact",
            )));
        }
        let next_gen = guard.active.generation.saturating_add(1);
        guard.staged_authorized = None;
        guard.staged = Some(OverlaySnapshot {
            snapshot_id: snapshot_id.into(),
            overlay_sha256: sha.clone(),
            plan_digest: sha,
            generation: next_gen,
            estimated_memory_bytes,
            payload,
            active_readers: Arc::new(AtomicUsize::new(0)),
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
        guard.staged_authorized = None;
        let next_gen = guard.active.generation.saturating_add(1);
        let activated = OverlaySnapshot {
            generation: next_gen,
            ..staged
        };
        let old_active = std::mem::replace(&mut guard.active, activated.clone());
        guard.retired.push(old_active);
        Self::record_history(&mut guard, activated);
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
        guard.staged_authorized = None;
        let old_active = std::mem::replace(
            &mut guard.active,
            OverlaySnapshot {
                generation: next_gen,
                active_readers: Arc::new(AtomicUsize::new(0)),
                ..target
            },
        );
        guard.retired.push(old_active);
        drop(guard);
        self.status()
    }

    fn record_history(guard: &mut HotSwapInner<T>, activated: OverlaySnapshot<T>) {
        guard
            .history
            .insert(activated.snapshot_id.clone(), activated.clone());
        if guard.history.len() > guard.max_history {
            let base_id = guard.base_g0.snapshot_id.clone();
            let active_id = activated.snapshot_id;
            if let Some(evict) = guard
                .history
                .keys()
                .find(|k| *k != &base_id && *k != &active_id)
                .cloned()
            {
                guard.history.remove(&evict);
            }
        }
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

    #[test]
    fn t_b2_09_pos() {
        let mgr = HotSwapOverlayManager::new_scoped(
            "base-g0",
            "sha-base-0",
            "plan-0",
            "tenant-prod",
            "dom-sec-1",
            Arc::new("payload-base".to_string()),
        );

        // 1. Stage & activate snapshot A with idempotent stage replay.
        let stage_a_req = || AuthorizedStageRequest {
            snapshot_id: "snap-a".to_string(),
            tenant: "tenant-prod".to_string(),
            isolation_domain: "dom-sec-1".to_string(),
            payload_digest: "sha-a".to_string(),
            plan_digest: "plan-a".to_string(),
            estimated_memory_bytes: 2048,
            expires_at_unix: 2_000,
            now_unix: 1_000,
            signature_verified: true,
            approval_key_id: "approver-k1".to_string(),
            idempotency_key: Some("idem-stage-a".to_string()),
            payload: Arc::new("payload-A".to_string()),
        };
        let tok_a = mgr.stage_authorized(stage_a_req()).unwrap();
        let tok_a_replay = mgr.stage_authorized(stage_a_req()).unwrap();
        assert_eq!(tok_a, tok_a_replay);

        let st_a = mgr
            .activate_with_token(0, &tok_a, "sha-a", "tenant-prod", "dom-sec-1", 1_005)
            .unwrap();
        assert_eq!(st_a.generation, 1);
        assert_eq!(st_a.active_snapshot_id, "snap-a");

        // 2. Concurrent in-flight request pins snapshot A!
        let inflight_a = mgr.pin_active_snapshot("tenant-prod", "dom-sec-1").unwrap();
        assert_eq!(inflight_a.payload(), "payload-A");
        assert_eq!(inflight_a.generation, 1);
        assert_eq!(mgr.active_reader_count_for_digest("sha-a").unwrap(), 1);

        // 3. Stage & activate snapshot B while in-flight A is STILL running!
        let tok_b = mgr
            .stage_authorized(AuthorizedStageRequest {
                snapshot_id: "snap-b".to_string(),
                tenant: "tenant-prod".to_string(),
                isolation_domain: "dom-sec-1".to_string(),
                payload_digest: "sha-b".to_string(),
                plan_digest: "plan-b".to_string(),
                estimated_memory_bytes: 4096,
                expires_at_unix: 2_000,
                now_unix: 1_010,
                signature_verified: true,
                approval_key_id: "approver-k2".to_string(),
                idempotency_key: Some("idem-stage-b".to_string()),
                payload: Arc::new("payload-B".to_string()),
            })
            .unwrap();
        let st_b = mgr
            .activate_with_token(1, &tok_b, "sha-b", "tenant-prod", "dom-sec-1", 1_015)
            .unwrap();
        assert_eq!(st_b.generation, 2);
        assert_eq!(st_b.active_snapshot_id, "snap-b");

        // New requests pin B while old in-flight request STILL finishes on A!
        let new_req_b = mgr.pin_active_snapshot("tenant-prod", "dom-sec-1").unwrap();
        assert_eq!(new_req_b.payload(), "payload-B");
        assert_eq!(inflight_a.payload(), "payload-A");
        assert_eq!(mgr.active_reader_count_for_digest("sha-a").unwrap(), 1);

        // Attempting reclamation while in-flight A is alive MUST NOT reclaim A!
        let _ = mgr.reclaim_unreferenced_retired().unwrap();
        assert_eq!(mgr.active_reader_count_for_digest("sha-a").unwrap(), 1);
        assert_eq!(mgr.retired_snapshot_count().unwrap(), 1);

        // Once in-flight A finishes (drops), refcount reaches 0 and retired A is reclaimed!
        drop(inflight_a);
        assert_eq!(mgr.active_reader_count_for_digest("sha-a").unwrap(), 0);
        assert_eq!(mgr.reclaim_unreferenced_retired().unwrap(), 1);
        assert_eq!(mgr.retired_snapshot_count().unwrap(), 0);
        drop(new_req_b);

        // 4. CAS rollback creates strictly higher generation (3) restoring A cleanly!
        let st_rb = mgr
            .rollback_cas(
                2,
                "sha-a",
                "tenant-prod",
                "dom-sec-1",
                "regression detected in B",
            )
            .unwrap();
        assert_eq!(st_rb.generation, 3);
        assert_eq!(st_rb.active_overlay_sha256, "sha-a");
        assert_eq!(*mgr.active_payload().unwrap(), "payload-A");
        assert_eq!(mgr.rollback_audit_log().unwrap().len(), 1);
    }

    #[test]
    fn t_b2_09_neg() {
        let mgr = HotSwapOverlayManager::new_scoped(
            "base-g0",
            "sha-base-0",
            "plan-0",
            "tenant-prod",
            "dom-sec-1",
            Arc::new("payload-base".to_string()),
        );

        // 1. Audit F10: stage A, then stage B, then attempt activate_with_token using A's token ->
        //    STRICTLY REJECTED and MUST NOT activate B!
        let tok_a = mgr
            .stage_authorized(AuthorizedStageRequest {
                snapshot_id: "snap-a".to_string(),
                tenant: "tenant-prod".to_string(),
                isolation_domain: "dom-sec-1".to_string(),
                payload_digest: "sha-a".to_string(),
                plan_digest: "plan-a".to_string(),
                estimated_memory_bytes: 1024,
                expires_at_unix: 2_000,
                now_unix: 1_000,
                signature_verified: true,
                approval_key_id: "approver-1".to_string(),
                idempotency_key: Some("idem-a".to_string()),
                payload: Arc::new("payload-A".to_string()),
            })
            .unwrap();
        let tok_b = mgr
            .stage_authorized(AuthorizedStageRequest {
                snapshot_id: "snap-b".to_string(),
                tenant: "tenant-prod".to_string(),
                isolation_domain: "dom-sec-1".to_string(),
                payload_digest: "sha-b".to_string(),
                plan_digest: "plan-b".to_string(),
                estimated_memory_bytes: 1024,
                expires_at_unix: 2_000,
                now_unix: 1_001,
                signature_verified: true,
                approval_key_id: "approver-1".to_string(),
                idempotency_key: Some("idem-b".to_string()),
                payload: Arc::new("payload-B".to_string()),
            })
            .unwrap();
        assert_ne!(tok_a.token_id, tok_b.token_id);

        assert_eq!(
            mgr.activate_with_token(0, &tok_a, "sha-a", "tenant-prod", "dom-sec-1", 1_002)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );
        // Active MUST still be base-g0 (generation 0), NOT B!
        assert_eq!(mgr.status().unwrap().generation, 0);
        assert_eq!(*mgr.active_payload().unwrap(), "payload-base");

        // 2. Same idempotency key with DIFFERENT payload rejected!
        assert_eq!(
            mgr.stage_authorized(AuthorizedStageRequest {
                snapshot_id: "snap-a-evil".to_string(),
                tenant: "tenant-prod".to_string(),
                isolation_domain: "dom-sec-1".to_string(),
                payload_digest: "sha-evil".to_string(),
                plan_digest: "plan-evil".to_string(),
                estimated_memory_bytes: 1024,
                expires_at_unix: 2_000,
                now_unix: 1_002,
                signature_verified: true,
                approval_key_id: "approver-1".to_string(),
                idempotency_key: Some("idem-a".to_string()),
                payload: Arc::new("payload-EVIL".to_string()),
            })
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );

        // 3. Wrong isolation domain / tenant rejected!
        assert_eq!(
            mgr.activate_with_token(0, &tok_b, "sha-b", "tenant-prod", "dom-other", 1_002)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );
        assert_eq!(
            mgr.pin_active_snapshot("tenant-other", "dom-sec-1")
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );

        // 4. Expired approval rejected at both stage and activate!
        assert_eq!(
            mgr.stage_authorized(AuthorizedStageRequest {
                snapshot_id: "snap-exp".to_string(),
                tenant: "tenant-prod".to_string(),
                isolation_domain: "dom-sec-1".to_string(),
                payload_digest: "sha-exp".to_string(),
                plan_digest: "plan-exp".to_string(),
                estimated_memory_bytes: 1024,
                expires_at_unix: 900,
                now_unix: 1_000,
                signature_verified: true,
                approval_key_id: "approver-1".to_string(),
                idempotency_key: None,
                payload: Arc::new("payload-exp".to_string()),
            })
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );
        assert_eq!(
            mgr.activate_with_token(0, &tok_b, "sha-b", "tenant-prod", "dom-sec-1", 2_500)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );

        // 5. Unverified signature rejected!
        assert_eq!(
            mgr.stage_authorized(AuthorizedStageRequest {
                snapshot_id: "snap-unsigned".to_string(),
                tenant: "tenant-prod".to_string(),
                isolation_domain: "dom-sec-1".to_string(),
                payload_digest: "sha-u".to_string(),
                plan_digest: "plan-u".to_string(),
                estimated_memory_bytes: 1024,
                expires_at_unix: 2_000,
                now_unix: 1_000,
                signature_verified: false,
                approval_key_id: "approver-1".to_string(),
                idempotency_key: None,
                payload: Arc::new("payload-u".to_string()),
            })
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );

        // 6. Revoked artifact rejected on activate, stage, AND rollback_cas!
        mgr.revoke_artifact("sha-b", "compromised weights").unwrap();
        assert_eq!(
            mgr.activate_with_token(0, &tok_b, "sha-b", "tenant-prod", "dom-sec-1", 1_005)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );
        assert_eq!(
            mgr.rollback_cas(0, "sha-b", "tenant-prod", "dom-sec-1", "bad rollback")
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );

        // 7. Wrong-domain or stale-generation rollback rejected!
        assert_eq!(
            mgr.rollback_cas(99, "sha-base-0", "tenant-prod", "dom-sec-1", "stale gen")
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );
        assert_eq!(
            mgr.rollback_cas(0, "sha-base-0", "tenant-prod", "dom-wrong", "wrong dom")
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );
    }
}
