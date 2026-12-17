//! Four-arm subprocess disk-reload evaluation (`recovery.compare.v1`, `Q39`) and re-exports
//! of A → B modular supernet handoff (`AHandoffManifest`, `Q41`).
//!
//! - Enforces [`guard_calibration_split`] so `sealed_holdout` / `test` / `blind` splits can never
//!   leak into recovery selection (`HOLDOUT_EXPOSED`, exit 32).
//! - Strictly rejects in-process FP32 fake-quant proxies (`ReloadSourceKind::InProcessFakeQuantProxy`
//!   or missing subprocess PID) with [`QuantErrorCode::ClosureIncomplete`] (exit 58).
//! - Honestly decomposes in-training proxy gain vs disk re-encoding loss while preserving negative
//!   or zero-gain recovery outcomes.

pub use crate::handoff::{
    AHandoffManifest, ApprovedVariantEntry, HANDOFF_MANIFEST_DOMAIN, HANDOFF_SCHEMA_V1,
    SUBNET_BINDING_DOMAIN, extract_standalone_subnet_package,
    verify_standalone_subnet_without_parent,
};

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use tensvode_quant_calibration::{
    PerturbationScore, SplitRole, guard_calibration_split,
    stats_score_layer_perturbation_with_targets,
};
use tensvode_quant_core::{CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode};

/// Canonical `TVQ1:` domain tag for [`RecoveryComparisonReport`] digests (`Q39`).
pub const RECOVERY_COMPARE_DOMAIN: &str = "recovery_compare";

/// The four mandatory evaluation arms required by `recovery.compare.v1` (`Q39`, §10).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RecoveryArmKind {
    MasterBaseline,
    UnrecoveredPtq,
    ShortBudgetControl,
    FullRecovered,
}

impl RecoveryArmKind {
    /// Deterministic 1-byte discriminant for canonical hashing.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::MasterBaseline => 0,
            Self::UnrecoveredPtq => 1,
            Self::ShortBudgetControl => 2,
            Self::FullRecovered => 3,
        }
    }

    /// All four required arms in canonical order.
    pub const ALL: [Self; 4] = [
        Self::MasterBaseline,
        Self::UnrecoveredPtq,
        Self::ShortBudgetControl,
        Self::FullRecovered,
    ];
}

/// Origin of the evaluated student/baseline outputs (`Q39`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ReloadSourceKind {
    /// Fresh isolated OS subprocess that loaded a sealed `TVQPACK` strictly from disk.
    SubprocessDiskTvqpack,
    /// In-process FP32 fake-quant proxy: strictly forbidden as a delivery evaluation receipt.
    InProcessFakeQuantProxy,
}

/// Single-arm evaluation receipt produced by an independent subprocess disk-reload run (`Q39`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArmEvalReceipt {
    pub arm: RecoveryArmKind,
    pub reload_source: ReloadSourceKind,
    pub subprocess_pid: Option<u32>,
    pub package_root_digest: Digest,
    pub dev_select_split_sha256: Digest,
    /// Optional in-training fake-quant proxy NLL recorded separately from disk-reloaded NLL.
    pub proxy_nll: Option<f64>,
    /// True disk-reloaded low-bit NLL measured in an isolated subprocess.
    pub reloaded_nll: f64,
    /// Forward KL divergence against master baseline logits (`>= 0.0`).
    pub kl_vs_master: f64,
    /// Top-1 token agreement fraction against master baseline (`0.0..=1.0`).
    pub top1_agree: f64,
    /// Code compile/execution pass rate (`0.0..=1.0`).
    pub code_exec_pass_rate: f64,
}

impl ArmEvalReceipt {
    fn validate(&self) -> CoreResult<()> {
        if self.reload_source == ReloadSourceKind::InProcessFakeQuantProxy {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "recovery.compare.v1",
                format!(
                    "arm {:?} used InProcessFakeQuantProxy; delivery evaluation requires SubprocessDiskTvqpack",
                    self.arm
                ),
            ));
        }
        match self.subprocess_pid {
            None | Some(0) => {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "recovery.compare.v1",
                    format!(
                        "arm {:?} missing valid isolated subprocess_pid for disk-reloaded TVQPACK evaluation",
                        self.arm
                    ),
                ));
            }
            Some(pid) if pid == std::process::id() => {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "recovery.compare.v1",
                    format!(
                        "arm {:?} reported in-process self PID {pid}; delivery evaluation requires an isolated subprocess",
                        self.arm
                    ),
                ));
            }
            Some(_) => {}
        }
        if self.package_root_digest == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "recovery.compare.v1",
                format!("arm {:?} has zero package_root_digest", self.arm),
            ));
        }
        if self.dev_select_split_sha256 == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "recovery.compare.v1",
                format!("arm {:?} has zero dev_select_split_sha256", self.arm),
            ));
        }
        if let Some(p) = self.proxy_nll
            && !p.is_finite()
        {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "recovery.compare.v1",
                format!("arm {:?} has non-finite proxy_nll", self.arm),
            ));
        }
        if !self.reloaded_nll.is_finite()
            || !self.kl_vs_master.is_finite()
            || self.kl_vs_master < 0.0
            || !self.top1_agree.is_finite()
            || !(0.0..=1.0).contains(&self.top1_agree)
            || !self.code_exec_pass_rate.is_finite()
            || !(0.0..=1.0).contains(&self.code_exec_pass_rate)
        {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "recovery.compare.v1",
                format!(
                    "arm {:?} contains non-finite or out-of-range metrics",
                    self.arm
                ),
            ));
        }
        Ok(())
    }

    fn canonical_encode(&self, enc: &mut CanonicalEncoder) -> CoreResult<()> {
        enc.write_u8(self.arm.tag());
        enc.write_u8(match self.reload_source {
            ReloadSourceKind::SubprocessDiskTvqpack => 1,
            ReloadSourceKind::InProcessFakeQuantProxy => 0,
        });
        enc.write_u32(self.subprocess_pid.unwrap_or(0));
        enc.write_digest(&self.package_root_digest);
        enc.write_digest(&self.dev_select_split_sha256);
        match self.proxy_nll {
            None => enc.write_u8(0),
            Some(p) => {
                enc.write_u8(1);
                enc.write_finite_f64(p)?;
            }
        }
        enc.write_finite_f64(self.reloaded_nll)?;
        enc.write_finite_f64(self.kl_vs_master)?;
        enc.write_finite_f64(self.top1_agree)?;
        enc.write_finite_f64(self.code_exec_pass_rate)?;
        Ok(())
    }
}

/// Complete four-arm recovery comparison report separating training gain from disk re-encoding loss
/// (`recovery.compare.v1`, `Q39`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecoveryComparisonReport {
    pub eval_split_name: String,
    pub dev_select_split_sha256: Digest,
    pub arms: BTreeMap<RecoveryArmKind, ArmEvalReceipt>,
    /// `ptq.reloaded_nll - master.reloaded_nll`.
    pub ptq_delta_nll_vs_master: f64,
    /// `short_budget_control.reloaded_nll - master.reloaded_nll`.
    pub short_budget_delta_nll_vs_master: f64,
    /// `full_recovered.reloaded_nll - master.reloaded_nll`.
    pub full_recovered_delta_nll_vs_master: f64,
    /// Net disk-reloaded NLL gain over unrecovered PTQ (`ptq - full`; negative = honest regression).
    pub net_reloaded_nll_gain: f64,
    /// Net disk-reloaded NLL gain of short-budget control over unrecovered PTQ (`ptq - short`).
    pub short_budget_net_nll_gain: f64,
    /// Additional disk-reloaded NLL gain of full recovery over short-budget control (`short - full`).
    pub budget_scaling_gain: f64,
    /// In-training fake-quant proxy NLL gain (`ptq.reloaded_nll - full.proxy_nll`), when reported.
    pub proxy_training_gain: Option<f64>,
    /// Disk re-encoding NLL loss (`full.reloaded_nll - full.proxy_nll`), when proxy is reported.
    /// Satisfies `net_reloaded_nll_gain == proxy_training_gain - reencoding_loss`.
    pub reencoding_loss: Option<f64>,
    /// Short-budget control disk re-encoding loss (`short.reloaded_nll - short.proxy_nll`).
    pub short_budget_reencoding_loss: Option<f64>,
    /// KL divergence reduction over unrecovered PTQ (`ptq.kl_vs_master - full.kl_vs_master`).
    pub kl_reduction: f64,
    /// Top-1 agreement change over unrecovered PTQ (`full.top1_agree - ptq.top1_agree`).
    pub top1_agree_delta: f64,
    /// Code execution pass-rate change over unrecovered PTQ (`full - ptq`).
    pub code_exec_pass_rate_delta: f64,
    /// Explicitly records zero or negative net reloaded gain without hiding or failing the archive.
    pub is_negative_or_no_gain: bool,
    /// Canonical `TVQ1:recovery_compare` SHA-256 digest of the report.
    pub report_digest: Digest,
}

/// Validates and compares all four subprocess disk-reloaded evaluation arms (`recovery.compare.v1`, `Q39`).
pub fn compare_four_arms(
    arms: &[ArmEvalReceipt],
    eval_split_name: &str,
) -> CoreResult<RecoveryComparisonReport> {
    guard_calibration_split(eval_split_name, SplitRole::DevSelect)?;

    let mut by_arm: BTreeMap<RecoveryArmKind, ArmEvalReceipt> = BTreeMap::new();
    let mut common_split_sha: Option<Digest> = None;

    for receipt in arms {
        receipt.validate()?;
        if let Some(prev_sha) = common_split_sha {
            if prev_sha != receipt.dev_select_split_sha256 {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "recovery.compare.v1",
                    format!(
                        "arm {:?} evaluated split {} != expected {}",
                        receipt.arm, receipt.dev_select_split_sha256, prev_sha
                    ),
                ));
            }
        } else {
            common_split_sha = Some(receipt.dev_select_split_sha256);
        }
        if by_arm.insert(receipt.arm, receipt.clone()).is_some() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "recovery.compare.v1",
                format!("duplicate evaluation receipt for arm {:?}", receipt.arm),
            ));
        }
    }

    let get_arm = |kind: RecoveryArmKind| -> CoreResult<&ArmEvalReceipt> {
        by_arm.get(&kind).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "recovery.compare.v1",
                format!("missing required evaluation arm {kind:?}"),
            )
        })
    };

    let master = get_arm(RecoveryArmKind::MasterBaseline)?;
    let ptq = get_arm(RecoveryArmKind::UnrecoveredPtq)?;
    let short_ctrl = get_arm(RecoveryArmKind::ShortBudgetControl)?;
    let full_rec = get_arm(RecoveryArmKind::FullRecovered)?;

    let dev_select_split_sha256 = common_split_sha.ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "recovery.compare.v1",
            "arms slice must be non-empty",
        )
    })?;

    let ptq_delta_nll_vs_master = ptq.reloaded_nll - master.reloaded_nll;
    let short_budget_delta_nll_vs_master = short_ctrl.reloaded_nll - master.reloaded_nll;
    let full_recovered_delta_nll_vs_master = full_rec.reloaded_nll - master.reloaded_nll;

    let net_reloaded_nll_gain = ptq.reloaded_nll - full_rec.reloaded_nll;
    let short_budget_net_nll_gain = ptq.reloaded_nll - short_ctrl.reloaded_nll;
    let budget_scaling_gain = short_ctrl.reloaded_nll - full_rec.reloaded_nll;

    let proxy_training_gain = full_rec.proxy_nll.map(|p| ptq.reloaded_nll - p);
    let reencoding_loss = full_rec.proxy_nll.map(|p| full_rec.reloaded_nll - p);
    let short_budget_reencoding_loss = short_ctrl.proxy_nll.map(|p| short_ctrl.reloaded_nll - p);

    let kl_reduction = ptq.kl_vs_master - full_rec.kl_vs_master;
    let top1_agree_delta = full_rec.top1_agree - ptq.top1_agree;
    let code_exec_pass_rate_delta = full_rec.code_exec_pass_rate - ptq.code_exec_pass_rate;
    let is_negative_or_no_gain = net_reloaded_nll_gain <= 0.0;

    let mut enc = CanonicalEncoder::new();
    enc.write_str(eval_split_name);
    enc.write_digest(&dev_select_split_sha256);
    for rec in by_arm.values() {
        rec.canonical_encode(&mut enc)?;
    }
    enc.write_finite_f64(net_reloaded_nll_gain)?;
    enc.write_bool(is_negative_or_no_gain);
    let report_digest = enc.finish_domain(RECOVERY_COMPARE_DOMAIN);

    Ok(RecoveryComparisonReport {
        eval_split_name: eval_split_name.to_owned(),
        dev_select_split_sha256,
        arms: by_arm,
        ptq_delta_nll_vs_master,
        short_budget_delta_nll_vs_master,
        full_recovered_delta_nll_vs_master,
        net_reloaded_nll_gain,
        short_budget_net_nll_gain,
        budget_scaling_gain,
        proxy_training_gain,
        reencoding_loss,
        short_budget_reencoding_loss,
        kl_reduction,
        top1_agree_delta,
        code_exec_pass_rate_delta,
        is_negative_or_no_gain,
        report_digest,
    })
}

/// Evaluates reloaded student logits against master baseline logits via exact FP64
/// `tensvode_quant_calibration::stats_score_layer_perturbation_with_targets` (`Q21`, `Q39`).
pub fn evaluate_reloaded_logits_vs_master(
    master_logits: &[f32],
    student_logits: &[f32],
    vocab_size: usize,
    target_token_ids: Option<&[usize]>,
) -> CoreResult<PerturbationScore> {
    stats_score_layer_perturbation_with_targets(
        master_logits,
        student_logits,
        vocab_size,
        target_token_ids,
    )
}

/// Computes exact FP64 mean negative log-likelihood (`-mean ln softmax(logits)[target]`).
pub fn compute_mean_nll_f64(
    logits: &[f32],
    vocab_size: usize,
    target_token_ids: &[usize],
) -> CoreResult<f64> {
    if vocab_size == 0
        || logits.is_empty()
        || !logits.len().is_multiple_of(vocab_size)
        || logits.len() / vocab_size != target_token_ids.len()
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "compute_mean_nll_f64",
            "logits shape and target_token_ids length mismatch",
        ));
    }
    let num_positions = target_token_ids.len();
    let mut sum_nll = 0.0_f64;
    for (pos, &target) in target_token_ids.iter().enumerate() {
        if target >= vocab_size {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "compute_mean_nll_f64",
                format!("target token {target} >= vocab_size {vocab_size}"),
            ));
        }
        let row = &logits[pos * vocab_size..(pos + 1) * vocab_size];
        let mut max_v = f64::NEG_INFINITY;
        for &v in row {
            if !v.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "compute_mean_nll_f64",
                    "non-finite logit rejected",
                ));
            }
            max_v = max_v.max(f64::from(v));
        }
        let mut sum_exp = 0.0_f64;
        for &v in row {
            sum_exp += (f64::from(v) - max_v).exp();
        }
        let lse = max_v + sum_exp.ln();
        sum_nll += lse - f64::from(row[target]);
    }
    Ok(sum_nll / (num_positions as f64))
}
