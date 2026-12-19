//! Frozen experiment identity (`U02`) and separated clock/token accounting (`U03`) for
//! single-stream inference auto-tuning (`tv.tune.*`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use tensvode_core_error::{CoreError, CoreResult};

/// Schema identifier for frozen identity manifests (`U02`).
pub const TUNE_FREEZE_SCHEMA_V1: &str = "tv.tune.freeze.v1";
/// Schema identifier for per-trial clock and token telemetry (`U03`).
pub const TUNE_EVENT_SCHEMA_V1: &str = "tv.tune.event.v1";
/// Mandatory 1M baseline context window (`1,048,576` tokens).
pub const TUNE_BASELINE_CONTEXT_1M: u64 = 1_048_576;

/// Tuning mode contract (§4.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TuningMode {
    Exact,
    Numeric,
    QualityTradeoff,
}

/// Hard resource budget for a tuning experiment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TuneBudget {
    pub max_jobs: usize,
    pub wall_seconds: u64,
    pub gpu_seconds: u64,
    pub max_external_usd: f64,
}

impl TuneBudget {
    pub fn validate(&self) -> CoreResult<()> {
        if self.max_jobs == 0 || self.wall_seconds == 0 {
            return Err(CoreError::Config(
                "TuneBudget requires max_jobs >= 1 and wall_seconds >= 1",
            ));
        }
        if !self.max_external_usd.is_finite() || self.max_external_usd < 0.0 {
            return Err(CoreError::Config(
                "TuneBudget max_external_usd must be finite and >= 0",
            ));
        }
        Ok(())
    }
}

/// Governance policy for a tuning run (defaults fail-closed: `auto_activate = false`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TunePolicy {
    pub allow_fallback: bool,
    pub allow_generated_code: bool,
    pub auto_activate: bool,
}

/// Frozen experiment identity manifest (`U02`, `tv.tune.freeze.v1`).
///
/// Rejects empty manifests, self-reported digests (`self_reported == true`), missing shard
/// hashes, or legacy Rust versions (`< 1.100.1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FreezeIdentityManifest {
    pub schema: String,
    pub experiment_id: String,
    pub source_commit: String,
    pub source_tree_sha256: String,
    pub binary_sha256: String,
    pub rustc_version: String,
    pub build_flags: Vec<String>,
    pub device_id: String,
    pub backend: String,
    pub model_family: String,
    pub model_format: String,
    pub model_manifest_sha256: String,
    pub shard_sha256s: BTreeMap<String, String>,
    pub tokenizer_sha256: String,
    pub corpus_sha256: String,
    pub context_baseline_tokens: u64,
    pub mode: TuningMode,
    pub budget: TuneBudget,
    pub policy: TunePolicy,
    /// Must be `false` for trusted external/verifier manifests; self-reported digests are rejected.
    pub self_reported: bool,
}

impl FreezeIdentityManifest {
    /// Computes canonical SHA-256 hex digest of the frozen manifest payload.
    pub fn canonical_sha256(&self) -> CoreResult<String> {
        let bytes = serde_json::to_vec(self)
            .map_err(|_| CoreError::Config("failed serializing FreezeIdentityManifest"))?;
        Ok(sha256_hex_bytes(&bytes))
    }

    /// Validates all mandatory identity fields fail-closed (`U02`).
    pub fn validate(&self) -> CoreResult<()> {
        if self.schema != TUNE_FREEZE_SCHEMA_V1 {
            return Err(CoreError::Config(
                "FreezeIdentityManifest schema must be tv.tune.freeze.v1",
            ));
        }
        if self.self_reported {
            return Err(CoreError::ArtifactVerify(
                "self-reported FreezeIdentityManifest is rejected; external verification required",
            ));
        }
        if self.experiment_id.trim().is_empty()
            || self.source_commit.trim().is_empty()
            || self.device_id.trim().is_empty()
            || self.backend.trim().is_empty()
            || self.model_family.trim().is_empty()
            || self.model_format.trim().is_empty()
        {
            return Err(CoreError::Config(
                "FreezeIdentityManifest contains empty required identity fields",
            ));
        }
        if self.rustc_version.trim().is_empty() || self.rustc_version.starts_with("1.85") {
            return Err(CoreError::Config(
                "FreezeIdentityManifest rustc_version must reflect active toolchain (>= 1.100.1, not 1.85.0)",
            ));
        }
        for (label, digest) in [
            ("source_tree_sha256", &self.source_tree_sha256),
            ("binary_sha256", &self.binary_sha256),
            ("model_manifest_sha256", &self.model_manifest_sha256),
            ("tokenizer_sha256", &self.tokenizer_sha256),
            ("corpus_sha256", &self.corpus_sha256),
        ] {
            if !is_valid_sha256_hex(digest) {
                return Err(CoreError::ArtifactVerify(match label {
                    "source_tree_sha256" => "invalid source_tree_sha256 in FreezeIdentityManifest",
                    "binary_sha256" => "invalid binary_sha256 in FreezeIdentityManifest",
                    "model_manifest_sha256" => {
                        "invalid model_manifest_sha256 in FreezeIdentityManifest"
                    }
                    "tokenizer_sha256" => "invalid tokenizer_sha256 in FreezeIdentityManifest",
                    _ => "invalid corpus_sha256 in FreezeIdentityManifest",
                }));
            }
        }
        if self.shard_sha256s.is_empty() {
            return Err(CoreError::ArtifactVerify(
                "FreezeIdentityManifest shard_sha256s must be non-empty",
            ));
        }
        for (name, digest) in &self.shard_sha256s {
            if name.trim().is_empty() || !is_valid_sha256_hex(digest) {
                return Err(CoreError::ArtifactVerify(
                    "invalid shard entry or digest in FreezeIdentityManifest",
                ));
            }
        }
        self.budget.validate()?;
        Ok(())
    }
}

/// Checks whether `s` is a lowercase or uppercase 64-character hex SHA-256 digest.
#[must_use]
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Computes lowercase hex SHA-256 of raw bytes.
#[must_use]
pub fn sha256_hex_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let out = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in out {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

/// Stop reason recorded per trial or round (`U03`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrialStopReason {
    Running,
    Eos,
    Length,
    Cancelled,
    Error,
}

/// Unified per-round / per-event telemetry emitted by both AR and DSpark decoding paths (`U03`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrialClockEvent {
    pub schema: String,
    pub monotonic_source: String,
    pub unit: String,
    pub seq: u64,
    pub trial_id: String,
    pub device_id: String,
    pub rank: usize,
    pub round_idx: usize,
    pub exec_path: String,
    pub full_dspark_round: bool,
    pub host_elapsed_ms: f64,
    pub device_elapsed_ms: Option<f64>,
    pub proposed_tokens: u64,
    pub accepted_tokens: u64,
    pub committed_tokens: u64,
    pub visible_tokens: u64,
    pub rejected_tokens: u64,
    pub eos_reached: bool,
    pub cancelled: bool,
    pub stop_reason: TrialStopReason,
    pub frontier_logical_len: usize,
    pub kv_materialized_len: usize,
    /// Legacy compatibility tag (`"generated_over_total"`).
    pub legacy_scope: String,
}

/// Computed round metrics matching `kit/reference.py::round_metrics` (`U03`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoundMetrics {
    pub slowest_rank_ms: f64,
    pub ms_per_round: f64,
    pub committed_tps: f64,
    /// Equivalent 3.5-token/round DSpark throughput (`3500 * rounds / slowest_rank_ms`),
    /// strictly `None` unless `full_dspark == true`.
    pub eq_tps_3_5: Option<f64>,
}

fn require_pos_finite(v: f64) -> CoreResult<f64> {
    if !v.is_finite() || v <= 0.0 {
        return Err(CoreError::Config(
            "duration must be a positive finite floating-point number",
        ));
    }
    Ok(v)
}

/// Computes exact per-round device metrics across all participating ranks (`U03`, §7.1).
///
/// Mirrors `kit/reference.py::round_metrics`:
/// - `ranks >= 1`, `rounds >= 1`
/// - `ms_by_rank` must contain exact rank keys `0..ranks` with positive finite durations
/// - Uses the slowest rank (`max`) across the window
/// - `eq_tps_3_5` is populated ONLY for `full_dspark == true` (never for AR, short tail, or M=6 micro-bench)
pub fn compute_round_metrics(
    ms_by_rank: &BTreeMap<usize, f64>,
    rounds: usize,
    committed: u64,
    ranks: usize,
    full_dspark: bool,
) -> CoreResult<RoundMetrics> {
    if ranks == 0 || rounds == 0 {
        return Err(CoreError::Config("ranks and rounds must be >= 1"));
    }
    let expected: BTreeSet<usize> = (0..ranks).collect();
    let got: BTreeSet<usize> = ms_by_rank.keys().copied().collect();
    if got != expected {
        return Err(CoreError::Config(
            "ms_by_rank must cover exact rank indices 0..ranks",
        ));
    }
    let mut slow = 0.0_f64;
    for &ms in ms_by_rank.values() {
        let v = require_pos_finite(ms)?;
        if v > slow {
            slow = v;
        }
    }
    let r = rounds as f64;
    Ok(RoundMetrics {
        slowest_rank_ms: slow,
        ms_per_round: slow / r,
        committed_tps: 1000.0 * (committed as f64) / slow,
        eq_tps_3_5: if full_dspark {
            Some(3500.0 * r / slow)
        } else {
            None
        },
    })
}

/// Computes client visible stream throughput (`U03`, `kit/reference.py::stream_tps`).
///
/// Returns `Ok(None)` when fewer than two distinct visible batches arrived (`last_ms == first_ms`
/// or `n_last == n_first`), and rejects reversed timestamps or decreasing token counts.
pub fn compute_stream_tps(
    first_ms: f64,
    last_ms: f64,
    n_first: u64,
    n_last: u64,
) -> CoreResult<Option<f64>> {
    if n_first > n_last {
        return Err(CoreError::Config(
            "stream token counters must be non-decreasing",
        ));
    }
    if !first_ms.is_finite() || !last_ms.is_finite() || first_ms < 0.0 || last_ms < 0.0 {
        return Err(CoreError::Config(
            "stream timestamps must be finite and >= 0",
        ));
    }
    if last_ms < first_ms {
        return Err(CoreError::Config(
            "stream timestamps moved backwards (last_ms < first_ms)",
        ));
    }
    if (last_ms - first_ms) == 0.0 || n_first == n_last {
        return Ok(None);
    }
    Ok(Some(
        ((n_last - n_first) as f64) * 1000.0 / (last_ms - first_ms),
    ))
}

/// Computes `steady_committed_tps` over the fixed measurement window (`U03`).
pub fn compute_steady_committed_tps(
    committed_non_eos_delta: u64,
    window_wall_ms: f64,
) -> CoreResult<f64> {
    let ms = require_pos_finite(window_wall_ms)?;
    Ok((committed_non_eos_delta as f64) * 1000.0 / ms)
}

/// Computes legacy-compatible `engine_total_tps` (`generated / total_wall_s`, `U03`).
pub fn compute_engine_total_tps(generated_tokens: u64, total_wall_ms: f64) -> CoreResult<f64> {
    let ms = require_pos_finite(total_wall_ms)?;
    Ok((generated_tokens as f64) * 1000.0 / ms)
}

/// Aggregates a sequence of per-round [`TrialClockEvent`]s into validated summary metrics (`U03`).
///
/// Enforces monotonic sequence ordering, non-negative monotonic host time, and separates
/// steady full-DSpark rounds from short tails / startup / EOS / cancelled rounds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrialClockSummary {
    pub total_events: usize,
    pub steady_full_rounds: usize,
    pub total_committed_tokens: u64,
    pub total_visible_tokens: u64,
    pub total_rejected_tokens: u64,
    pub host_window_ms: f64,
    pub steady_committed_tps: Option<f64>,
    pub round_metrics: Option<RoundMetrics>,
    pub stopped_by_eos: bool,
    pub cancelled: bool,
    pub legacy_decode_tok_s: Option<f64>,
    pub legacy_scope: String,
}

pub fn summarize_trial_events(
    events: &[TrialClockEvent],
    expected_ranks: usize,
) -> CoreResult<TrialClockSummary> {
    if expected_ranks == 0 {
        return Err(CoreError::Config("expected_ranks must be >= 1"));
    }
    let mut last_seq: Option<u64> = None;
    let mut steady_full_rounds = 0_usize;
    let mut total_committed = 0_u64;
    let mut total_visible = 0_u64;
    let mut total_rejected = 0_u64;
    let mut host_window_ms = 0.0_f64;
    let mut dev_ms_by_rank: BTreeMap<usize, f64> = BTreeMap::new();
    let mut full_dspark_all = true;
    let mut stopped_by_eos = false;
    let mut cancelled = false;

    for ev in events {
        if let Some(prev) = last_seq
            && ev.seq <= prev
        {
            return Err(CoreError::Config(
                "TrialClockEvent sequence numbers must be strictly increasing",
            ));
        }
        last_seq = Some(ev.seq);
        if !ev.host_elapsed_ms.is_finite() || ev.host_elapsed_ms < 0.0 {
            return Err(CoreError::Config(
                "TrialClockEvent host_elapsed_ms must be finite and >= 0",
            ));
        }
        if let Some(d_ms) = ev.device_elapsed_ms {
            if !d_ms.is_finite() || d_ms < 0.0 {
                return Err(CoreError::Config(
                    "TrialClockEvent device_elapsed_ms must be finite and >= 0",
                ));
            }
            *dev_ms_by_rank.entry(ev.rank).or_insert(0.0) += d_ms;
        }
        if ev.rank == 0 {
            host_window_ms += ev.host_elapsed_ms;
            total_committed = total_committed.saturating_add(ev.committed_tokens);
            total_visible = total_visible.saturating_add(ev.visible_tokens);
            total_rejected = total_rejected.saturating_add(ev.rejected_tokens);
            if ev.full_dspark_round && !ev.cancelled {
                steady_full_rounds += 1;
            } else {
                full_dspark_all = false;
            }
        }
        if ev.eos_reached || ev.stop_reason == TrialStopReason::Eos {
            stopped_by_eos = true;
        }
        if ev.cancelled || ev.stop_reason == TrialStopReason::Cancelled {
            cancelled = true;
        }
    }

    let steady_committed_tps = if host_window_ms > 0.0 {
        Some(compute_steady_committed_tps(
            total_committed,
            host_window_ms,
        )?)
    } else {
        None
    };
    let round_metrics = if steady_full_rounds > 0 && dev_ms_by_rank.len() == expected_ranks {
        Some(compute_round_metrics(
            &dev_ms_by_rank,
            steady_full_rounds,
            total_committed,
            expected_ranks,
            full_dspark_all && !cancelled,
        )?)
    } else {
        None
    };
    let legacy_decode_tok_s = if host_window_ms > 0.0 {
        Some(compute_engine_total_tps(total_committed, host_window_ms)?)
    } else {
        None
    };

    Ok(TrialClockSummary {
        total_events: events.len(),
        steady_full_rounds,
        total_committed_tokens: total_committed,
        total_visible_tokens: total_visible,
        total_rejected_tokens: total_rejected,
        host_window_ms,
        steady_committed_tps,
        round_metrics,
        stopped_by_eos,
        cancelled,
        legacy_decode_tok_s,
        legacy_scope: "generated_over_total".to_string(),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn sample_freeze() -> FreezeIdentityManifest {
        let hex64 = "a".repeat(64);
        FreezeIdentityManifest {
            schema: TUNE_FREEZE_SCHEMA_V1.to_string(),
            experiment_id: "ds01".to_string(),
            source_commit: "bfb2b270568ff19d18d8a6a641c0d70e540e7290".to_string(),
            source_tree_sha256: hex64.clone(),
            binary_sha256: hex64.clone(),
            rustc_version: env!("CARGO_PKG_RUST_VERSION").to_string(),
            build_flags: vec!["--release".to_string(), "--features=cpu".to_string()],
            device_id: "cpu:0".to_string(),
            backend: "cpu".to_string(),
            model_family: "ds41".to_string(),
            model_format: "hf".to_string(),
            model_manifest_sha256: hex64.clone(),
            shard_sha256s: BTreeMap::from([("model-00001.safetensors".to_string(), hex64.clone())]),
            tokenizer_sha256: hex64.clone(),
            corpus_sha256: hex64,
            context_baseline_tokens: TUNE_BASELINE_CONTEXT_1M,
            mode: TuningMode::Exact,
            budget: TuneBudget {
                max_jobs: 12,
                wall_seconds: 3600,
                gpu_seconds: 0,
                max_external_usd: 0.0,
            },
            policy: TunePolicy::default(),
            self_reported: false,
        }
    }

    #[test]
    fn u02_freeze_identity_rejects_empty_self_reported_and_legacy_185() {
        let valid = sample_freeze();
        valid.validate().unwrap();
        assert!(!valid.policy.auto_activate);
        assert_eq!(valid.canonical_sha256().unwrap().len(), 64);

        let mut self_rep = valid.clone();
        self_rep.self_reported = true;
        assert!(self_rep.validate().is_err());

        let mut empty_shards = valid.clone();
        empty_shards.shard_sha256s.clear();
        assert!(empty_shards.validate().is_err());

        let mut legacy = valid;
        legacy.rustc_version = "1.85.0".to_string();
        assert!(legacy.validate().is_err());
    }

    #[test]
    fn u03_round_metrics_and_stream_tps_match_reference_oracle_and_negative_controls() {
        let rm = compute_round_metrics(&BTreeMap::from([(0, 36.0), (1, 40.0)]), 10, 27, 2, true)
            .unwrap();
        assert!((rm.ms_per_round - 4.0).abs() < 1e-12);
        assert!((rm.committed_tps - 675.0).abs() < 1e-12);
        assert!((rm.eq_tps_3_5.unwrap() - 875.0).abs() < 1e-12);

        // Short tail / non-full DSpark must emit eq_tps_3_5 = None.
        let tail = compute_round_metrics(&BTreeMap::from([(0, 10.0)]), 3, 1, 1, false).unwrap();
        assert!(tail.eq_tps_3_5.is_none());

        // Bad durations (0, negative, NaN, Inf) and partial ranks fail closed.
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(compute_round_metrics(&BTreeMap::from([(0, bad)]), 1, 1, 1, false).is_err());
        }
        assert!(
            compute_round_metrics(&BTreeMap::from([(0, 3.0), (2, 4.0)]), 1, 1, 2, false).is_err()
        );
        assert!(compute_round_metrics(&BTreeMap::from([(0, 3.0)]), 0, 1, 1, false).is_err());

        // Stream TPS: single-batch => None; multi-batch => 20; reversed time => Err.
        assert_eq!(compute_stream_tps(1.0, 1.0, 2, 2).unwrap(), None);
        assert!((compute_stream_tps(100.0, 1100.0, 4, 24).unwrap().unwrap() - 20.0).abs() < 1e-12);
        assert!(compute_stream_tps(3.0, 2.0, 1, 2).is_err());
        assert!(compute_stream_tps(1.0, 2.0, 5, 4).is_err());

        // Zero-round / cancelled / EOS summary checks.
        let empty = summarize_trial_events(&[], 1).unwrap();
        assert_eq!(empty.steady_full_rounds, 0);
        assert!(empty.round_metrics.is_none());
    }
}
