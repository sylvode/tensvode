//! Independent execution-plan hot-swap lifecycle with in-flight request pinning, GPU completion
//! drain, and monotonic-generation rollback (`U21`, `plan-leases.json`).

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{CoreError, CoreResult};

/// Immutable execution plan bound to one monotonic `plan_generation` (`U21`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPlanRecord {
    pub plan_generation: u64,
    pub plan_id: String,
    pub plan_digest: String,
    pub base_weights_generation: u64,
}

/// Active request lease pinning a specific `plan_generation` until request completion (`U21`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPlanLease {
    pub request_id: u64,
    pub plan_generation: u64,
    pub plan_id: String,
}

/// Audit record emitted on every activation or rollback (`U21`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanTransitionAudit {
    pub from_generation: u64,
    pub to_generation: u64,
    pub plan_id: String,
    pub is_rollback: bool,
}

/// Manages monotonic `plan_generation` hot-swaps, request pinning, GPU drain, and rollback (`U21`).
#[derive(Clone, Debug)]
pub struct ExecutionPlanHotSwapManager {
    active: ExecutionPlanRecord,
    previous: Option<ExecutionPlanRecord>,
    draining: BTreeMap<u64, ExecutionPlanRecord>,
    in_flight_by_gen: BTreeMap<u64, BTreeSet<u64>>,
    used_tokens: BTreeSet<String>,
    gpu_completed_gens: BTreeSet<u64>,
    next_generation: u64,
    audit_log: Vec<PlanTransitionAudit>,
}

impl ExecutionPlanHotSwapManager {
    pub fn new(
        plan_id: impl Into<String>,
        plan_digest: impl Into<String>,
        base_weights_generation: u64,
    ) -> Self {
        Self {
            active: ExecutionPlanRecord {
                plan_generation: 1,
                plan_id: plan_id.into(),
                plan_digest: plan_digest.into(),
                base_weights_generation,
            },
            previous: None,
            draining: BTreeMap::new(),
            in_flight_by_gen: BTreeMap::new(),
            used_tokens: BTreeSet::new(),
            gpu_completed_gens: BTreeSet::new(),
            next_generation: 2,
            audit_log: Vec::new(),
        }
    }

    #[must_use]
    pub fn active(&self) -> &ExecutionPlanRecord {
        &self.active
    }

    #[must_use]
    pub fn audit_log(&self) -> &[PlanTransitionAudit] {
        &self.audit_log
    }

    /// Pins the currently active `plan_generation` for an incoming request.
    pub fn acquire_request_lease(&mut self, request_id: u64) -> ExecutionPlanLease {
        let gen_id = self.active.plan_generation;
        self.in_flight_by_gen
            .entry(gen_id)
            .or_default()
            .insert(request_id);
        ExecutionPlanLease {
            request_id,
            plan_generation: gen_id,
            plan_id: self.active.plan_id.clone(),
        }
    }

    /// Releases a pinned request lease on completion.
    pub fn release_request_lease(&mut self, lease: &ExecutionPlanLease) -> CoreResult<()> {
        let Some(set) = self.in_flight_by_gen.get_mut(&lease.plan_generation) else {
            return Err(CoreError::Config("unknown request lease generation"));
        };
        if !set.remove(&lease.request_id) {
            return Err(CoreError::Config(
                "request lease already released or unknown",
            ));
        }
        if set.is_empty() {
            self.in_flight_by_gen.remove(&lease.plan_generation);
        }
        Ok(())
    }

    /// Marks GPU completion for a draining generation (ignores late/duplicate events safely).
    pub fn notify_gpu_completed(&mut self, plan_generation: u64) {
        self.gpu_completed_gens.insert(plan_generation);
    }

    /// Activates a verified candidate plan strictly validating:
    /// - unique non-empty activation token (rejects duplicate/stale tokens),
    /// - matching `expected_base_generation`,
    /// - matching `base_weights_generation`,
    /// - pre-activation resource check (`allocate_ok`: if false/OOM, active plan stays untouched!).
    pub fn activate_plan(
        &mut self,
        activation_token: &str,
        expected_base_generation: u64,
        plan_id: impl Into<String>,
        plan_digest: impl Into<String>,
        base_weights_generation: u64,
        allocate_ok: bool,
    ) -> CoreResult<u64> {
        if activation_token.trim().is_empty() || self.used_tokens.contains(activation_token) {
            return Err(CoreError::Config(
                "duplicate, empty, or stale activation token rejected",
            ));
        }
        if expected_base_generation != self.active.plan_generation {
            return Err(CoreError::Config(
                "stale base plan_generation mismatch before activation",
            ));
        }
        if base_weights_generation != self.active.base_weights_generation {
            return Err(CoreError::InvalidLayout(
                "candidate plan base_weights_generation does not match active weights",
            ));
        }
        if !allocate_ok {
            return Err(CoreError::ResourceExhausted(
                "candidate plan activation OOM; active plan preserved unchanged",
            ));
        }
        self.used_tokens.insert(activation_token.to_string());
        let new_gen = self.next_generation;
        self.next_generation += 1;
        let old = std::mem::replace(
            &mut self.active,
            ExecutionPlanRecord {
                plan_generation: new_gen,
                plan_id: plan_id.into(),
                plan_digest: plan_digest.into(),
                base_weights_generation,
            },
        );
        self.audit_log.push(PlanTransitionAudit {
            from_generation: old.plan_generation,
            to_generation: new_gen,
            plan_id: self.active.plan_id.clone(),
            is_rollback: false,
        });
        self.previous = Some(old.clone());
        self.draining.insert(old.plan_generation, old);
        Ok(new_gen)
    }

    /// Monotonically rolls back to the previous plan (bumping `plan_generation` upward so old and
    /// post-rollback requests remain distinguishable, while preserving exact plan digest parity!).
    pub fn rollback_monotonic(&mut self) -> CoreResult<u64> {
        let prev = self.previous.clone().ok_or(CoreError::Config(
            "no previous execution plan available for rollback",
        ))?;
        let new_gen = self.next_generation;
        self.next_generation += 1;
        let old = std::mem::replace(
            &mut self.active,
            ExecutionPlanRecord {
                plan_generation: new_gen,
                plan_id: prev.plan_id.clone(),
                plan_digest: prev.plan_digest.clone(),
                base_weights_generation: prev.base_weights_generation,
            },
        );
        self.audit_log.push(PlanTransitionAudit {
            from_generation: old.plan_generation,
            to_generation: new_gen,
            plan_id: self.active.plan_id.clone(),
            is_rollback: true,
        });
        self.draining.insert(old.plan_generation, old);
        Ok(new_gen)
    }

    /// Reclaims draining generations whose in-flight request count is 0 AND GPU completion arrived.
    pub fn reclaim_drained(&mut self) -> Vec<u64> {
        let ready: Vec<u64> = self
            .draining
            .keys()
            .copied()
            .filter(|g| {
                !self.in_flight_by_gen.contains_key(g) && self.gpu_completed_gens.contains(g)
            })
            .collect();
        for g in &ready {
            self.draining.remove(g);
        }
        ready
    }

    #[must_use]
    pub fn draining_generations(&self) -> Vec<u64> {
        self.draining.keys().copied().collect()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn u21_pins_inflight_rejects_stale_and_oom_and_rolls_back_monotonically() {
        let mut mgr = ExecutionPlanHotSwapManager::new("default_plan", "dig_v1", 7);
        let req_old = mgr.acquire_request_lease(101);
        assert_eq!(req_old.plan_generation, 1);

        // OOM leaves gen 1 untouched.
        assert!(
            mgr.activate_plan("tok1", 1, "cand_a", "dig_v2", 7, false)
                .is_err()
        );
        assert_eq!(mgr.active().plan_generation, 1);

        // Activate cand_a -> gen 2; duplicate token and stale base gen fail closed.
        let g2 = mgr
            .activate_plan("tok1", 1, "cand_a", "dig_v2", 7, true)
            .unwrap();
        assert_eq!(g2, 2);
        assert!(
            mgr.activate_plan("tok1", 2, "cand_b", "dig_v3", 7, true)
                .is_err()
        );
        assert!(
            mgr.activate_plan("tok2", 1, "cand_b", "dig_v3", 7, true)
                .is_err()
        );

        // Gen 1 cannot be reclaimed while req_old is in-flight OR before GPU completion.
        mgr.notify_gpu_completed(1);
        assert!(mgr.reclaim_drained().is_empty());
        mgr.release_request_lease(&req_old).unwrap();
        assert_eq!(mgr.reclaim_drained(), vec![1]);

        // Monotonic rollback restores dig_v1 at generation 3 (> 2).
        let g3 = mgr.rollback_monotonic().unwrap();
        assert_eq!(g3, 3);
        assert_eq!(mgr.active().plan_digest, "dig_v1");
        assert_eq!(mgr.active().plan_id, "default_plan");
        let req_new = mgr.acquire_request_lease(202);
        assert_eq!(req_new.plan_generation, 3);

        // Late/duplicate GPU completion event for already-reclaimed gen 1 is harmless.
        mgr.notify_gpu_completed(1);
        assert_eq!(mgr.active().plan_generation, 3);
    }
}
