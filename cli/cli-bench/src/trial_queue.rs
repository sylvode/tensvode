//! Background trial queue with exclusive device-group leases, budget accounting, idempotency,
//! late-result quarantine, and crash-safe event-log recovery (`U22`, §8.1).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tensvode_bench_core::trial::{TUNE_EVENT_SCHEMA_V1, TuneBudget};
use tensvode_core_error::{CoreError, CoreResult};

/// Trial lifecycle state (§8.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrialJobState {
    Proposed,
    Validated,
    Built,
    Queued,
    Screening,
    Shortlisted,
    Verifying,
    Recommended,
    Rejected,
    Blocked,
    Cancelled,
    Expired,
    NoGain,
}

/// Append-only deduplicated queue event (`tv.tune.event.v1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TuneQueueEvent {
    pub schema: String,
    pub experiment_id: String,
    pub candidate_id: String,
    pub attempt: u32,
    pub sequence: u64,
    pub state: TrialJobState,
    pub device_group: String,
    pub lease_id: Option<u64>,
    pub wall_seconds_delta: u64,
    pub gpu_seconds_delta: u64,
    pub external_usd_delta: f64,
    pub note: String,
}

/// Active exclusive measurement lease for one device group.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceGroupLease {
    pub lease_id: u64,
    pub device_group: String,
    pub candidate_id: String,
    pub expires_at_epoch_s: u64,
}

/// Materialized job record tracked by [`BackgroundTrialQueue`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrialJobRecord {
    pub experiment_id: String,
    pub candidate_id: String,
    pub attempt: u32,
    pub state: TrialJobState,
    pub device_group: String,
    pub job_dir: PathBuf,
    pub active_lease: Option<DeviceGroupLease>,
    pub score_recorded: bool,
}

/// Budget consumption ledger enforced before every dispatch (`U22`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BudgetConsumption {
    pub jobs_dispatched: usize,
    pub wall_seconds_used: u64,
    pub gpu_seconds_used: u64,
    pub external_usd_used: f64,
}

/// Crash-recoverable, idempotent background trial queue (`U22`).
pub struct BackgroundTrialQueue {
    run_dir: PathBuf,
    experiment_id: String,
    budget: TuneBudget,
    consumed: BudgetConsumption,
    next_lease_id: u64,
    seen_event_keys: BTreeSet<(String, String, u32, u64)>,
    device_leases: BTreeMap<String, DeviceGroupLease>,
    jobs: BTreeMap<String, TrialJobRecord>,
    quarantined_events: Vec<TuneQueueEvent>,
}

impl BackgroundTrialQueue {
    /// Creates or recovers a queue from `run_dir/events.jsonl` (`U22`).
    pub fn open_or_recover(
        run_dir: &Path,
        experiment_id: impl Into<String>,
        budget: TuneBudget,
    ) -> CoreResult<Self> {
        budget.validate()?;
        fs::create_dir_all(run_dir.join("candidates"))
            .map_err(|e| CoreError::IoError(format!("create queue candidates dir: {e}")))?;
        fs::create_dir_all(run_dir.join("quarantine"))
            .map_err(|e| CoreError::IoError(format!("create queue quarantine dir: {e}")))?;

        let mut q = Self {
            run_dir: run_dir.to_path_buf(),
            experiment_id: experiment_id.into(),
            budget,
            consumed: BudgetConsumption::default(),
            next_lease_id: 1,
            seen_event_keys: BTreeSet::new(),
            device_leases: BTreeMap::new(),
            jobs: BTreeMap::new(),
            quarantined_events: Vec::new(),
        };

        let log_path = run_dir.join("events.jsonl");
        if log_path.is_file() {
            let raw = fs::read_to_string(&log_path)
                .map_err(|e| CoreError::IoError(format!("read queue events.jsonl: {e}")))?;
            for line in raw.lines().filter(|l| !l.trim().is_empty()) {
                let ev: TuneQueueEvent = serde_json::from_str(line)
                    .map_err(|_| CoreError::ArtifactCorrupted("corrupt event in events.jsonl"))?;
                q.apply_recovered_event(ev);
            }
        }
        Ok(q)
    }

    fn apply_recovered_event(&mut self, ev: TuneQueueEvent) {
        let key = (
            ev.experiment_id.clone(),
            ev.candidate_id.clone(),
            ev.attempt,
            ev.sequence,
        );
        if !self.seen_event_keys.insert(key) {
            return;
        }
        if let Some(lid) = ev.lease_id {
            self.next_lease_id = self.next_lease_id.max(lid + 1);
        }
        self.consumed.wall_seconds_used = self
            .consumed
            .wall_seconds_used
            .saturating_add(ev.wall_seconds_delta);
        self.consumed.gpu_seconds_used = self
            .consumed
            .gpu_seconds_used
            .saturating_add(ev.gpu_seconds_delta);
        self.consumed.external_usd_used += ev.external_usd_delta;

        let job_dir = self.run_dir.join("candidates").join(&ev.candidate_id);
        let is_new = !self.jobs.contains_key(&ev.candidate_id);
        if is_new {
            self.consumed.jobs_dispatched += 1;
        }
        let rec = self
            .jobs
            .entry(ev.candidate_id.clone())
            .or_insert_with(|| TrialJobRecord {
                experiment_id: ev.experiment_id.clone(),
                candidate_id: ev.candidate_id.clone(),
                attempt: ev.attempt,
                state: ev.state,
                device_group: ev.device_group.clone(),
                job_dir,
                active_lease: None,
                score_recorded: false,
            });
        rec.attempt = rec.attempt.max(ev.attempt);
        rec.state = ev.state;
        if matches!(
            ev.state,
            TrialJobState::Recommended
                | TrialJobState::Rejected
                | TrialJobState::Blocked
                | TrialJobState::Cancelled
                | TrialJobState::Expired
                | TrialJobState::NoGain
        ) {
            rec.active_lease = None;
            self.device_leases.remove(&ev.device_group);
        }
        if matches!(ev.state, TrialJobState::Recommended | TrialJobState::NoGain) {
            rec.score_recorded = true;
        }
    }

    fn append_event(&mut self, ev: &TuneQueueEvent) -> CoreResult<()> {
        let key = (
            ev.experiment_id.clone(),
            ev.candidate_id.clone(),
            ev.attempt,
            ev.sequence,
        );
        if !self.seen_event_keys.insert(key) {
            return Ok(());
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.run_dir.join("events.jsonl"))
            .map_err(|e| CoreError::IoError(format!("open events.jsonl: {e}")))?;
        let line =
            serde_json::to_string(ev).map_err(|_| CoreError::Config("serialize queue event"))?;
        writeln!(f, "{line}")
            .map_err(|e| CoreError::IoError(format!("append events.jsonl: {e}")))?;
        Ok(())
    }

    /// Submits a candidate idempotently (`U22`): duplicate `(candidate_id, attempt)` submission
    /// returns the existing record without double-counting budget or duplicate scoring.
    pub fn submit_candidate(
        &mut self,
        candidate_id: &str,
        attempt: u32,
        device_group: &str,
        estimated_external_usd: f64,
    ) -> CoreResult<TrialJobRecord> {
        if candidate_id.trim().is_empty() || device_group.trim().is_empty() {
            return Err(CoreError::Config(
                "candidate_id and device_group must be non-empty",
            ));
        }
        if let Some(existing) = self.jobs.get(candidate_id)
            && existing.attempt == attempt
        {
            return Ok(existing.clone());
        }
        if self.consumed.jobs_dispatched >= self.budget.max_jobs {
            return Err(CoreError::ResourceExhausted(
                "TuneBudget max_jobs exhausted",
            ));
        }
        if self.consumed.wall_seconds_used >= self.budget.wall_seconds {
            return Err(CoreError::ResourceExhausted(
                "TuneBudget wall_seconds exhausted",
            ));
        }
        if estimated_external_usd < 0.0
            || !estimated_external_usd.is_finite()
            || self.consumed.external_usd_used + estimated_external_usd
                > self.budget.max_external_usd + 1e-12
        {
            return Err(CoreError::ResourceExhausted(
                "TuneBudget max_external_usd forbids this paid operation",
            ));
        }

        let job_dir = self.run_dir.join("candidates").join(candidate_id);
        fs::create_dir_all(&job_dir)
            .map_err(|e| CoreError::IoError(format!("create candidate job dir: {e}")))?;
        let ev = TuneQueueEvent {
            schema: TUNE_EVENT_SCHEMA_V1.to_string(),
            experiment_id: self.experiment_id.clone(),
            candidate_id: candidate_id.to_string(),
            attempt,
            sequence: 1,
            state: TrialJobState::Queued,
            device_group: device_group.to_string(),
            lease_id: None,
            wall_seconds_delta: 0,
            gpu_seconds_delta: 0,
            external_usd_delta: estimated_external_usd,
            note: "submitted".to_string(),
        };
        self.append_event(&ev)?;
        self.consumed.jobs_dispatched += 1;
        self.consumed.external_usd_used += estimated_external_usd;
        let rec = TrialJobRecord {
            experiment_id: self.experiment_id.clone(),
            candidate_id: candidate_id.to_string(),
            attempt,
            state: TrialJobState::Queued,
            device_group: device_group.to_string(),
            job_dir,
            active_lease: None,
            score_recorded: false,
        };
        self.jobs.insert(candidate_id.to_string(), rec.clone());
        Ok(rec)
    }

    /// Acquires exclusive measurement lease for `device_group` (`U22`), rejecting concurrent
    /// measurement on the same device group while allowing expired leases to be reclaimed.
    pub fn acquire_measurement_lease(
        &mut self,
        candidate_id: &str,
        now_epoch_s: u64,
        lease_ttl_s: u64,
    ) -> CoreResult<DeviceGroupLease> {
        let (device_group, attempt) = {
            let job = self
                .jobs
                .get(candidate_id)
                .ok_or(CoreError::Config("unknown candidate_id"))?;
            (job.device_group.clone(), job.attempt)
        };
        if let Some(cur) = self.device_leases.get(&device_group)
            && cur.expires_at_epoch_s > now_epoch_s
            && cur.candidate_id != candidate_id
        {
            return Err(CoreError::ResourceExhausted(
                "device group already exclusively leased by another active measurement",
            ));
        }
        let lease_id = self.next_lease_id;
        self.next_lease_id += 1;
        let lease = DeviceGroupLease {
            lease_id,
            device_group: device_group.clone(),
            candidate_id: candidate_id.to_string(),
            expires_at_epoch_s: now_epoch_s.saturating_add(lease_ttl_s.max(1)),
        };
        self.device_leases
            .insert(device_group.clone(), lease.clone());
        let ev = TuneQueueEvent {
            schema: TUNE_EVENT_SCHEMA_V1.to_string(),
            experiment_id: self.experiment_id.clone(),
            candidate_id: candidate_id.to_string(),
            attempt,
            sequence: 2,
            state: TrialJobState::Screening,
            device_group,
            lease_id: Some(lease_id),
            wall_seconds_delta: 0,
            gpu_seconds_delta: 0,
            external_usd_delta: 0.0,
            note: "lease_acquired".to_string(),
        };
        self.append_event(&ev)?;
        if let Some(job) = self.jobs.get_mut(candidate_id) {
            job.state = TrialJobState::Screening;
            job.active_lease = Some(lease.clone());
        }
        Ok(lease)
    }

    /// Records completion result for a leased job. If the lease has expired or does not match,
    /// routes the late write into `quarantine/` and refuses to update active state (`U22`).
    /// Also forbids duplicate scoring of an already scored candidate!
    pub fn record_completion(
        &mut self,
        candidate_id: &str,
        lease_id: u64,
        now_epoch_s: u64,
        final_state: TrialJobState,
        wall_seconds: u64,
        gpu_seconds: u64,
    ) -> CoreResult<bool> {
        let job = self
            .jobs
            .get(candidate_id)
            .ok_or(CoreError::Config("unknown candidate_id"))?
            .clone();
        if job.score_recorded {
            return Err(CoreError::Config(
                "duplicate scoring forbidden: candidate already has a recorded terminal score",
            ));
        }
        let lease_valid = job
            .active_lease
            .as_ref()
            .is_some_and(|l| l.lease_id == lease_id && now_epoch_s <= l.expires_at_epoch_s);

        let ev = TuneQueueEvent {
            schema: TUNE_EVENT_SCHEMA_V1.to_string(),
            experiment_id: self.experiment_id.clone(),
            candidate_id: candidate_id.to_string(),
            attempt: job.attempt,
            sequence: 3,
            state: if lease_valid {
                final_state
            } else {
                TrialJobState::Expired
            },
            device_group: job.device_group.clone(),
            lease_id: Some(lease_id),
            wall_seconds_delta: wall_seconds,
            gpu_seconds_delta: gpu_seconds,
            external_usd_delta: 0.0,
            note: if lease_valid {
                "completed".to_string()
            } else {
                "expired_lease_quarantined".to_string()
            },
        };

        if !lease_valid {
            let q_path = self
                .run_dir
                .join("quarantine")
                .join(format!("{candidate_id}_lease{lease_id}.json"));
            let body = serde_json::to_vec_pretty(&ev)
                .map_err(|_| CoreError::Config("serialize quarantined event"))?;
            fs::write(&q_path, body)
                .map_err(|e| CoreError::IoError(format!("write quarantine file: {e}")))?;
            self.quarantined_events.push(ev);
            return Ok(false);
        }

        self.append_event(&ev)?;
        self.consumed.wall_seconds_used =
            self.consumed.wall_seconds_used.saturating_add(wall_seconds);
        self.consumed.gpu_seconds_used = self.consumed.gpu_seconds_used.saturating_add(gpu_seconds);
        self.device_leases.remove(&job.device_group);
        if let Some(j) = self.jobs.get_mut(candidate_id) {
            j.state = final_state;
            j.active_lease = None;
            j.score_recorded = true;
        }
        Ok(true)
    }

    #[must_use]
    pub fn jobs(&self) -> &BTreeMap<String, TrialJobRecord> {
        &self.jobs
    }

    #[must_use]
    pub fn consumed(&self) -> &BudgetConsumption {
        &self.consumed
    }

    #[must_use]
    pub fn quarantined_count(&self) -> usize {
        self.quarantined_events.len()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn u22_queue_idempotency_device_exclusion_lease_expiry_budget_and_crash_recovery() {
        let dir = std::env::temp_dir().join(format!("tv_u22_q_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let budget = TuneBudget {
            max_jobs: 2,
            wall_seconds: 100,
            gpu_seconds: 100,
            max_external_usd: 0.0,
        };

        let mut q = BackgroundTrialQueue::open_or_recover(&dir, "exp_q", budget.clone()).unwrap();
        // 1. Paid submission rejected when max_external_usd == 0.
        assert!(q.submit_candidate("paid_cand", 1, "gpu:0", 1.50).is_err());

        // 2. Idempotent duplicate submission does not double-count max_jobs.
        let r1 = q.submit_candidate("c1", 1, "gpu:0", 0.0).unwrap();
        let r1_dup = q.submit_candidate("c1", 1, "gpu:0", 0.0).unwrap();
        assert_eq!(r1.candidate_id, r1_dup.candidate_id);
        assert_eq!(q.consumed().jobs_dispatched, 1);

        let _ = q.submit_candidate("c2", 1, "gpu:0", 0.0).unwrap();
        // 3. Budget max_jobs=2 exhausted on 3rd distinct candidate.
        assert!(q.submit_candidate("c3", 1, "gpu:0", 0.0).is_err());

        // 4. Exclusive device-group lease prevents concurrent measurement on gpu:0.
        let lease1 = q.acquire_measurement_lease("c1", 1000, 30).unwrap();
        assert!(q.acquire_measurement_lease("c2", 1010, 30).is_err());

        // 5. Late write after lease expiration (t=1050 > 1030) goes to quarantine and does NOT update state.
        let accepted = q
            .record_completion(
                "c1",
                lease1.lease_id,
                1050,
                TrialJobState::Recommended,
                10,
                0,
            )
            .unwrap();
        assert!(!accepted);
        assert_eq!(q.quarantined_count(), 1);
        assert_eq!(q.jobs()["c1"].state, TrialJobState::Screening);

        // 6. Valid lease succeeds; duplicate scoring is forbidden!
        let lease1b = q.acquire_measurement_lease("c1", 1060, 30).unwrap();
        assert!(
            q.record_completion("c1", lease1b.lease_id, 1070, TrialJobState::NoGain, 12, 0)
                .unwrap()
        );
        assert!(
            q.record_completion(
                "c1",
                lease1b.lease_id,
                1071,
                TrialJobState::Recommended,
                1,
                0
            )
            .is_err()
        );

        // 7. Crash recovery reconstructs exact state and budget from events.jsonl.
        let recovered = BackgroundTrialQueue::open_or_recover(&dir, "exp_q", budget).unwrap();
        assert_eq!(recovered.jobs().len(), 2);
        assert_eq!(recovered.jobs()["c1"].state, TrialJobState::NoGain);
        assert_eq!(recovered.consumed().wall_seconds_used, 12);

        let _ = fs::remove_dir_all(&dir);
    }
}
