//! Single-factor ablation replay (`bench.replay.v1`, `E01`–`E07`, `Q40`), full-archive Pareto
//! frontier extraction, and re-exports of the `Q45` ultra-low-bit stress pipeline from
//! [`crate::stress_q45`].

pub use crate::stress_q45::{
    LayerStressDistortion, StressLayerInput, ULTRA_LOW_BIT_STRESS_DOMAIN, UltraLowBitOverheadBytes,
    UltraLowBitStressConfig, UltraLowBitStressReport, audit_bpw_claim_against_overhead,
    run_ultra_low_bit_stress_q45,
};

use crate::bootstrap::{BootstrapSummary, PROD_GATE_MAX_DELTA_NLL_CI95_UB};
use serde::{Deserialize, Serialize};
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
};
use tensvode_quant_ir::{validate_no_host_path, validate_non_empty_id};

/// Canonical `TVQ1:` domain tag for [`BenchReplayReport`] digests (`bench.replay.v1`).
pub const BENCH_REPLAY_DOMAIN: &str = "bench_replay_v1";

/// Canonical seven single-factor quantization ablations (`E01`–`E07`, `Q40`, `Q64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AblationId {
    /// `E01`: Pure-ALU `tv.ds_ih4_swar_v1` vs 2D codebook `tv.ds_pair_v1` throughput & distortion.
    E01Ih4VsPair,
    /// `E02`: Cross-layer end-to-end sensitivity (emergent edge-layer protection) vs local MSE.
    E02SensitivityVsLocalMse,
    /// `E03`: Block Walsh-Hadamard sign-then-transform order and block-size ablation.
    E03HadamardOrder,
    /// `E04`: Online A8 Hadamard dynamic activation quantization vs A16 Hadamard baseline.
    E04A8VsA16Hadamard,
    /// `E05`: Multi-stage sparse residual & transform-domain low-rank error correction ablation.
    E05ResidualAndCorrection,
    /// `E06`: Engram NVMe SSD small-page `4 KiB` (15 rows) vs `16 KiB` (62 rows) read amplification.
    E06Engram4KVs16K,
    /// `E07`: Ultra-low-bit `1-bit + sparse residual + rotation + VQ + gather` stress (`Q45`).
    E07UltraLowBitStress,
}

impl AblationId {
    /// All seven ablations in canonical order (`E01`–`E07`).
    pub const ALL: [Self; 7] = [
        Self::E01Ih4VsPair,
        Self::E02SensitivityVsLocalMse,
        Self::E03HadamardOrder,
        Self::E04A8VsA16Hadamard,
        Self::E05ResidualAndCorrection,
        Self::E06Engram4KVs16K,
        Self::E07UltraLowBitStress,
    ];

    /// Canonical wire identifier matching `quant-verify-receipt.v1.schema.json` (`"E01"`..`"E07"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::E01Ih4VsPair => "E01",
            Self::E02SensitivityVsLocalMse => "E02",
            Self::E03HadamardOrder => "E03",
            Self::E04A8VsA16Hadamard => "E04",
            Self::E05ResidualAndCorrection => "E05",
            Self::E06Engram4KVs16K => "E06",
            Self::E07UltraLowBitStress => "E07",
        }
    }

    /// Parses `"E01"`..`"E07"` into [`AblationId`].
    pub fn parse(code: &str) -> CoreResult<Self> {
        for item in Self::ALL {
            if item.as_str() == code {
                return Ok(item);
            }
        }
        Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "AblationId::parse",
            format!("unknown ablation id `{code}` (expected E01..E07)"),
        ))
    }

    /// Canonical 1-byte discriminant for `TVQ1:` hashing.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::E01Ih4VsPair => 1,
            Self::E02SensitivityVsLocalMse => 2,
            Self::E03HadamardOrder => 3,
            Self::E04A8VsA16Hadamard => 4,
            Self::E05ResidualAndCorrection => 5,
            Self::E06Engram4KVs16K => 6,
            Self::E07UltraLowBitStress => 7,
        }
    }
}

/// Multi-objective cost-quality observation archived for Pareto frontier analysis (`Q40`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParetoPoint {
    pub label: String,
    pub codec_id: String,
    pub bpw_index: f64,
    pub bpw_weights: f64,
    pub bpw_package: f64,
    pub delta_nll_ci95_ub: f64,
    pub code_exec_pass_rate: f64,
    pub decode_tok_s: f64,
    pub peak_memory_bytes: u64,
    pub release_scope: String,
}

impl ParetoPoint {
    /// Validates finite values, monotonic `bpw_index <= bpw_weights <= bpw_package`, and path hygiene.
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("ParetoPoint.label", &self.label)?;
        validate_no_host_path("ParetoPoint.label", &self.label)?;
        validate_non_empty_id("ParetoPoint.codec_id", &self.codec_id)?;
        validate_no_host_path("ParetoPoint.codec_id", &self.codec_id)?;
        validate_non_empty_id("ParetoPoint.release_scope", &self.release_scope)?;
        validate_no_host_path("ParetoPoint.release_scope", &self.release_scope)?;

        if !self.bpw_index.is_finite()
            || !self.bpw_weights.is_finite()
            || !self.bpw_package.is_finite()
            || !self.delta_nll_ci95_ub.is_finite()
            || !self.code_exec_pass_rate.is_finite()
            || !self.decode_tok_s.is_finite()
        {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "ParetoPoint::validate",
                format!("point `{}` contains non-finite numeric metric", self.label),
            ));
        }
        if self.bpw_index <= 0.0
            || self.bpw_weights + 1e-12 < self.bpw_index
            || self.bpw_package + 1e-12 < self.bpw_weights
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "ParetoPoint::validate",
                format!(
                    "point `{}` violates 0 < bpw_index ({:.4}) <= bpw_weights ({:.4}) <= bpw_package ({:.4})",
                    self.label, self.bpw_index, self.bpw_weights, self.bpw_package
                ),
            ));
        }
        if !(0.0..=1.0).contains(&self.code_exec_pass_rate) || self.decode_tok_s < 0.0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "ParetoPoint::validate",
                format!(
                    "point `{}` has out-of-range pass_rate ({:.4}) or decode_tok_s ({:.4})",
                    self.label, self.code_exec_pass_rate, self.decode_tok_s
                ),
            ));
        }
        Ok(())
    }

    fn canonical_encode(&self, enc: &mut CanonicalEncoder) -> CoreResult<()> {
        enc.write_str(&self.label);
        enc.write_str(&self.codec_id);
        enc.write_finite_f64(self.bpw_index)?;
        enc.write_finite_f64(self.bpw_weights)?;
        enc.write_finite_f64(self.bpw_package)?;
        enc.write_finite_f64(self.delta_nll_ci95_ub)?;
        enc.write_finite_f64(self.code_exec_pass_rate)?;
        enc.write_finite_f64(self.decode_tok_s)?;
        enc.write_u64(self.peak_memory_bytes);
        enc.write_str(&self.release_scope);
        Ok(())
    }
}

/// Returns `true` iff `a` Pareto-dominates `b`:
/// lower-is-better (`bpw_package`, `delta_nll_ci95_ub`, `peak_memory_bytes`) AND
/// higher-is-better (`code_exec_pass_rate`, `decode_tok_s`), strictly better on at least one axis.
#[must_use]
pub fn dominates(a: &ParetoPoint, b: &ParetoPoint) -> bool {
    let not_worse = a.bpw_package <= b.bpw_package
        && a.delta_nll_ci95_ub <= b.delta_nll_ci95_ub
        && a.peak_memory_bytes <= b.peak_memory_bytes
        && a.code_exec_pass_rate >= b.code_exec_pass_rate
        && a.decode_tok_s >= b.decode_tok_s;
    let strictly_better = a.bpw_package < b.bpw_package
        || a.delta_nll_ci95_ub < b.delta_nll_ci95_ub
        || a.peak_memory_bytes < b.peak_memory_bytes
        || a.code_exec_pass_rate > b.code_exec_pass_rate
        || a.decode_tok_s > b.decode_tok_s;
    not_worse && strictly_better
}

/// Computes the deterministic non-dominated Pareto frontier from `points` while leaving the full
/// caller archive untouched (`Q40`).
#[must_use]
pub fn compute_pareto_frontier(points: &[ParetoPoint]) -> Vec<ParetoPoint> {
    let mut frontier = Vec::new();
    for (i, cand) in points.iter().enumerate() {
        let dominated = points
            .iter()
            .enumerate()
            .any(|(j, other)| i != j && dominates(other, cand));
        if !dominated {
            frontier.push(cand.clone());
        }
    }
    frontier.sort_by(|a, b| {
        a.bpw_package
            .total_cmp(&b.bpw_package)
            .then_with(|| a.delta_nll_ci95_ub.total_cmp(&b.delta_nll_ci95_ub))
            .then_with(|| a.label.cmp(&b.label))
    });
    frontier
}

/// Single archived point annotated with frontier membership and negative-result disclosure (`Q40`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArchivedParetoEntry {
    pub point: ParetoPoint,
    pub is_pareto_frontier: bool,
    pub is_negative_or_dominated: bool,
}

/// Request payload for `bench.replay.v1` (`Q40`, §5.1 row 48).
#[derive(Clone, Debug, PartialEq)]
pub struct BenchReplayRequest<'a> {
    pub case_id: String,
    pub ablation_id: AblationId,
    pub candidate_sha256: Digest,
    pub plan_id: Digest,
    pub total_executed_runs: usize,
    pub points: &'a [ParetoPoint],
    pub bootstrap: Option<BootstrapSummary>,
}

/// Complete replay report for `bench.replay.v1` preserving ALL negative & dominated outcomes (`Q40`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchReplayReport {
    pub case_id: String,
    pub ablation_id: AblationId,
    pub candidate_sha256: Digest,
    pub plan_id: Digest,
    pub total_executed_runs: usize,
    pub full_archive: Vec<ArchivedParetoEntry>,
    pub pareto_frontier: Vec<ParetoPoint>,
    pub negative_result_count: usize,
    pub bootstrap: Option<BootstrapSummary>,
    pub replay_digest: Digest,
}

/// Executes deterministic `bench.replay.v1` archiving ALL points (positive and negative) and
/// flagging the non-dominated frontier (`Q40`, §5.1 row 48).
///
/// Rejects cherry-picking when `total_executed_runs != points.len()` (`ClosureIncomplete`, exit 58).
pub fn bench_replay_v1(
    req: &BenchReplayRequest<'_>,
    cancel: &CancelToken,
) -> CoreResult<BenchReplayReport> {
    cancel.check("bench.replay.v1")?;
    validate_non_empty_id("bench.replay.v1.case_id", &req.case_id)?;
    validate_no_host_path("bench.replay.v1.case_id", &req.case_id)?;
    if req.candidate_sha256 == Digest::zero() || req.plan_id == Digest::zero() {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "bench.replay.v1",
            "candidate_sha256 and plan_id must be non-zero digests",
        ));
    }
    if req.points.is_empty() || req.total_executed_runs != req.points.len() {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "bench.replay.v1",
            format!(
                "negative-result suppression / subset cherry-picking rejected: total_executed_runs={}, archived_points={}",
                req.total_executed_runs,
                req.points.len()
            ),
        ));
    }
    for point in req.points {
        point.validate()?;
    }

    let pareto_frontier = compute_pareto_frontier(req.points);
    let mut full_archive = Vec::with_capacity(req.points.len());
    let mut negative_result_count = 0_usize;

    for (i, point) in req.points.iter().enumerate() {
        let is_dominated = req
            .points
            .iter()
            .enumerate()
            .any(|(j, other)| i != j && dominates(other, point));
        let is_pareto_frontier = !is_dominated;
        let fails_nll_gate = point.delta_nll_ci95_ub > PROD_GATE_MAX_DELTA_NLL_CI95_UB;
        let is_negative_or_dominated = is_dominated || fails_nll_gate;
        if is_negative_or_dominated {
            negative_result_count += 1;
        }
        full_archive.push(ArchivedParetoEntry {
            point: point.clone(),
            is_pareto_frontier,
            is_negative_or_dominated,
        });
    }

    let mut enc = CanonicalEncoder::new();
    enc.write_str(&req.case_id);
    enc.write_u8(req.ablation_id.tag());
    enc.write_digest(&req.candidate_sha256);
    enc.write_digest(&req.plan_id);
    enc.write_u64(req.total_executed_runs as u64);
    for entry in &full_archive {
        entry.point.canonical_encode(&mut enc)?;
        enc.write_bool(entry.is_pareto_frontier);
        enc.write_bool(entry.is_negative_or_dominated);
    }
    if let Some(ref b) = req.bootstrap {
        enc.write_u8(1);
        enc.write_digest(&b.summary_digest);
    } else {
        enc.write_u8(0);
    }
    let replay_digest = enc.finish_domain(BENCH_REPLAY_DOMAIN);

    Ok(BenchReplayReport {
        case_id: req.case_id.clone(),
        ablation_id: req.ablation_id,
        candidate_sha256: req.candidate_sha256,
        plan_id: req.plan_id,
        total_executed_runs: req.total_executed_runs,
        full_archive,
        pareto_frontier,
        negative_result_count,
        bootstrap: req.bootstrap.clone(),
        replay_digest,
    })
}
