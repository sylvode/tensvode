//! Quantized recovery QAT driver (`Q37`, `Q39`), four-arm subprocess evaluation comparison,
//! A->B modular supernet handoff driver (`Q41`), and hard 30-minute V100 wall-clock deadline
//! enforcement with automatic RAII staging cleanup (`MAX_V100_RECOVERY_SECS = 1800`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
pub use tensvode_quant_recovery::{
    AHandoffManifest, ApprovedVariantEntry, ArmEvalReceipt, BaseSourceKind, CancelToken, Digest,
    FrozenBaseGuard, HANDOFF_SCHEMA_V1, QatForwardSaved, QatGroupConfig, QatSteGrads,
    RecoveryArmKind, RecoveryComparisonReport, ReloadSourceKind, TRAIN_LORA_OR_SFT_DIRECT_ON_GGUF,
    compare_four_arms, compute_mean_nll_f64, evaluate_reloaded_logits_vs_master,
    extract_standalone_subnet_package, guard_base_source_for_training, qat_fake_quant,
    qat_fake_quant_with_scales, qat_ste_backward, verify_standalone_subnet_without_parent,
};

/// Hard 30-minute V100 wall-clock deadline cap for any single recovery run (`Q39`).
pub const MAX_V100_RECOVERY_SECS: u64 = 1800;

/// Global 1M context baseline (`1,048,576` tokens) recorded in recovery driver configuration.
pub const BASELINE_CONTEXT_TOKENS_1M: u64 = 1_048_576;

/// Wall-clock deadline and RAII staging cleanup guard enforcing `<= MAX_V100_RECOVERY_SECS` (`1800s`).
///
/// Any registered scratch/staging paths are automatically deleted when the deadline expires or if
/// the guard is dropped before [`Self::mark_committed`] is called.
#[derive(Debug)]
pub struct RecoveryTimeoutCleanupGuard {
    deadline: Instant,
    max_duration: Duration,
    cancel: CancelToken,
    cleanup_paths: Vec<PathBuf>,
    committed: bool,
    timed_out: bool,
}

impl RecoveryTimeoutCleanupGuard {
    /// Creates a guard bounded by `timeout_secs`, strictly capped at [`MAX_V100_RECOVERY_SECS`].
    pub fn new(timeout_secs: u64, cancel: CancelToken) -> CoreResult<Self> {
        if timeout_secs == 0 || timeout_secs > MAX_V100_RECOVERY_SECS {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "RecoveryTimeoutCleanupGuard::new",
                format!(
                    "timeout_secs={timeout_secs} exceeds hard V100 cap 1..={MAX_V100_RECOVERY_SECS}"
                ),
            ));
        }
        Self::with_duration(Duration::from_secs(timeout_secs), cancel)
    }

    /// Creates a guard bounded by an explicit `Duration` strictly within `(0, MAX_V100_RECOVERY_SECS]`.
    pub fn with_duration(max_duration: Duration, cancel: CancelToken) -> CoreResult<Self> {
        let cap = Duration::from_secs(MAX_V100_RECOVERY_SECS);
        if max_duration.is_zero() || max_duration > cap {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "RecoveryTimeoutCleanupGuard::with_duration",
                format!(
                    "max_duration={max_duration:?} outside allowed (0, {MAX_V100_RECOVERY_SECS}s]"
                ),
            ));
        }
        let now = Instant::now();
        Ok(Self {
            deadline: now + max_duration,
            max_duration,
            cancel,
            cleanup_paths: Vec::new(),
            committed: false,
            timed_out: false,
        })
    }

    /// Registers a temporary staging file or directory for automatic cleanup on timeout or drop.
    pub fn register_cleanup_path(&mut self, path: PathBuf) {
        self.cleanup_paths.push(path);
    }

    #[must_use]
    pub const fn cancel_token(&self) -> &CancelToken {
        &self.cancel
    }

    #[must_use]
    pub const fn max_duration(&self) -> Duration {
        self.max_duration
    }

    #[must_use]
    pub const fn timed_out(&self) -> bool {
        self.timed_out
    }

    #[must_use]
    pub fn remaining(&self) -> Duration {
        self.deadline.saturating_duration_since(Instant::now())
    }

    /// Checks cooperative cancellation and wall-clock deadline; on expiration, cancels the token,
    /// immediately purges all uncommitted staging paths, and fails closed with [`CoreError::Cancelled`].
    pub fn check_deadline(&mut self, stage: &'static str) -> CoreResult<()> {
        if Instant::now() >= self.deadline {
            self.timed_out = true;
            self.cancel.cancel();
            self.cleanup_registered_paths();
            return Err(CoreError::Cancelled(
                "V100 recovery 30-minute wall-clock deadline exceeded; uncommitted staging cleaned up",
            ));
        }
        self.cancel.check(stage)
    }

    /// Marks the recovery output as committed so `Drop` preserves committed artifacts.
    pub fn mark_committed(&mut self) {
        self.committed = true;
    }

    fn cleanup_registered_paths(&mut self) {
        for path in self.cleanup_paths.drain(..) {
            if path.is_dir() {
                let _ = fs::remove_dir_all(&path);
            } else if path.exists() {
                let _ = fs::remove_file(&path);
            }
        }
    }
}

impl Drop for RecoveryTimeoutCleanupGuard {
    fn drop(&mut self) {
        if !self.committed {
            self.cancel.cancel();
            self.cleanup_registered_paths();
        }
    }
}

/// Configuration for grouped FP16-scale QAT recovery training (`Q37`, `Q39`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantRecoveryTrainConfig {
    pub qat_cfg: QatGroupConfig,
    pub steps: usize,
    pub lr_weights: f32,
    pub lr_scales: f32,
    pub max_wall_clock_secs: u64,
    pub baseline_context_tokens: u64,
}

impl QuantRecoveryTrainConfig {
    #[must_use]
    pub const fn default_4bit(steps: usize) -> Self {
        Self {
            qat_cfg: QatGroupConfig {
                bits: 4,
                group_size: 4,
                s_min: 1e-4,
                freeze_discrete_indices: false,
            },
            steps,
            lr_weights: 0.15,
            lr_scales: 0.01,
            max_wall_clock_secs: MAX_V100_RECOVERY_SECS,
            baseline_context_tokens: BASELINE_CONTEXT_TOKENS_1M,
        }
    }
}

/// Outcome of a bounded QAT recovery training run prior to disk `TVQPACK` sealing (`Q37`, `Q39`).
#[derive(Clone, Debug, PartialEq)]
pub struct QuantRecoveryTrainOutcome {
    pub steps_executed: usize,
    pub initial_proxy_nll: f64,
    pub final_proxy_nll: f64,
    pub final_master_weights: Vec<f32>,
    pub final_scales: Vec<f32>,
    pub final_saved: QatForwardSaved,
    pub base_verified_unchanged: bool,
}

/// Computes `Y = X @ W^T` for `X: [m, k]` and canonical `W: [n, k]`.
#[must_use]
pub fn matmul_x_wt_f32(x: &[f32], m: usize, k: usize, w_nk: &[f32], n: usize) -> Vec<f32> {
    let mut y = vec![0.0_f32; m * n];
    for tok in 0..m {
        for out_n in 0..n {
            let mut acc = 0.0_f64;
            for col in 0..k {
                acc += f64::from(x[tok * k + col]) * f64::from(w_nk[out_n * k + col]);
            }
            y[tok * n + out_n] = acc as f32;
        }
    }
    y
}

/// Executes guarded grouped FP16-scale QAT recovery training using `qat_fake_quant` and
/// `qat_ste_backward`, enforcing [`FrozenBaseGuard`] (blocking bare-GGUF with exit 59 and
/// verifying frozen base SHA-256 invariance with exit 62) and [`RecoveryTimeoutCleanupGuard`]
/// (`<= MAX_V100_RECOVERY_SECS = 1800`, `Q37` + `Q39`).
#[allow(clippy::too_many_arguments)]
pub fn run_quant_recovery_qat_training(
    init_weights_nk: &[f32],
    rows_n: usize,
    cols_k: usize,
    x_train: &[f32],
    target_tokens: &[usize],
    cfg: &QuantRecoveryTrainConfig,
    base_guard: &FrozenBaseGuard,
    trainable_param_name: &str,
    frozen_base_segments: &BTreeMap<String, Vec<u8>>,
    timeout_guard: &mut RecoveryTimeoutCleanupGuard,
) -> CoreResult<QuantRecoveryTrainOutcome> {
    if cfg.max_wall_clock_secs == 0 || cfg.max_wall_clock_secs > MAX_V100_RECOVERY_SECS {
        return Err(CoreError::quant(
            QuantErrorCode::BudgetInfeasible,
            "run_quant_recovery_qat_training",
            format!(
                "max_wall_clock_secs={} exceeds MAX_V100_RECOVERY_SECS={MAX_V100_RECOVERY_SECS}",
                cfg.max_wall_clock_secs
            ),
        ));
    }
    if rows_n == 0
        || cols_k == 0
        || init_weights_nk.len() != rows_n.saturating_mul(cols_k)
        || target_tokens.is_empty()
        || x_train.len() != target_tokens.len().saturating_mul(cols_k)
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "run_quant_recovery_qat_training",
            "shape mismatch across init_weights_nk, x_train, and target_tokens",
        ));
    }
    if !cfg.lr_weights.is_finite() || cfg.lr_weights < 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "run_quant_recovery_qat_training",
            "lr_weights must be finite and >= 0.0",
        ));
    }
    base_guard.validate()?;
    base_guard.assert_trainable_param(trainable_param_name)?;
    timeout_guard.check_deadline("quant_recovery_init")?;

    let mut master_w = init_weights_nk.to_vec();
    let (fq0, mut saved) = qat_fake_quant(&master_w, &cfg.qat_cfg, timeout_guard.cancel_token())?;
    let logits0 = matmul_x_wt_f32(x_train, target_tokens.len(), cols_k, &fq0, rows_n);
    let initial_proxy_nll = compute_mean_nll_f64(&logits0, rows_n, target_tokens)?;
    let mut cur_scales: Vec<f32> = saved
        .saved_f16_scales
        .iter()
        .map(|&bits| {
            let max_v = f64::from(cfg.qat_cfg.s_min);
            // Decode FP16 positive scale via qat_ste_backward's zero-lr passthrough or direct scale.
            let decoded = half_bits_to_f32_positive(bits);
            (f64::from(decoded).max(max_v)) as f32
        })
        .collect();

    let mut steps_executed = 0_usize;
    let num_tokens = target_tokens.len();
    for _ in 0..cfg.steps {
        timeout_guard.check_deadline("quant_recovery_step")?;
        let (fq_w, step_saved) = qat_fake_quant_with_scales(
            &master_w,
            &cur_scales,
            &cfg.qat_cfg,
            timeout_guard.cancel_token(),
        )?;
        let logits = matmul_x_wt_f32(x_train, num_tokens, cols_k, &fq_w, rows_n);
        let grad_w_fq = compute_ce_weight_grad(x_train, &logits, target_tokens, rows_n, cols_k)?;
        let grads = qat_ste_backward(
            &grad_w_fq,
            &master_w,
            &step_saved,
            &cfg.qat_cfg,
            cfg.lr_scales,
        )?;
        if !cfg.qat_cfg.freeze_discrete_indices {
            for (w, &gw) in master_w.iter_mut().zip(grads.grad_weights.iter()) {
                *w -= cfg.lr_weights * gw;
            }
        }
        cur_scales = grads.updated_scales;
        saved = step_saved;
        steps_executed += 1;
    }

    timeout_guard.check_deadline("quant_recovery_finalize")?;
    let (final_fq, final_saved) = if steps_executed == 0 {
        (fq0, saved)
    } else {
        qat_fake_quant_with_scales(
            &master_w,
            &cur_scales,
            &cfg.qat_cfg,
            timeout_guard.cancel_token(),
        )?
    };
    let final_logits = matmul_x_wt_f32(x_train, num_tokens, cols_k, &final_fq, rows_n);
    let final_proxy_nll = compute_mean_nll_f64(&final_logits, rows_n, target_tokens)?;
    base_guard.verify_base_unchanged(frozen_base_segments)?;

    Ok(QuantRecoveryTrainOutcome {
        steps_executed,
        initial_proxy_nll,
        final_proxy_nll,
        final_master_weights: master_w,
        final_scales: cur_scales,
        final_saved,
        base_verified_unchanged: true,
    })
}

fn half_bits_to_f32_positive(bits: u16) -> f32 {
    let exp = (bits >> 10) & 0x1f;
    let mant = bits & 0x03ff;
    if exp == 0 {
        if mant == 0 {
            return 0.0;
        }
        return (f32::from(mant) / 1024.0) * 2.0_f32.powi(-14);
    }
    if exp == 0x1f {
        return f32::NAN;
    }
    (1.0 + f32::from(mant) / 1024.0) * 2.0_f32.powi(i32::from(exp) - 15)
}

fn compute_ce_weight_grad(
    x: &[f32],
    logits: &[f32],
    targets: &[usize],
    rows_n: usize,
    cols_k: usize,
) -> CoreResult<Vec<f32>> {
    let num_tokens = targets.len();
    let inv_t = 1.0_f64 / (num_tokens as f64);
    let mut grad_w = vec![0.0_f64; rows_n * cols_k];
    for (tok, &target) in targets.iter().enumerate() {
        if target >= rows_n {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "compute_ce_weight_grad",
                format!("target token {target} >= vocab rows_n={rows_n}"),
            ));
        }
        let row = &logits[tok * rows_n..(tok + 1) * rows_n];
        let max_v = row
            .iter()
            .fold(f64::NEG_INFINITY, |a, &v| a.max(f64::from(v)));
        let mut probs = vec![0.0_f64; rows_n];
        let mut sum_exp = 0.0_f64;
        for (i, &v) in row.iter().enumerate() {
            let e = (f64::from(v) - max_v).exp();
            probs[i] = e;
            sum_exp += e;
        }
        let x_row = &x[tok * cols_k..(tok + 1) * cols_k];
        for n in 0..rows_n {
            let p = probs[n] / sum_exp;
            let dl_dy = (p - if n == target { 1.0 } else { 0.0 }) * inv_t;
            let dst = &mut grad_w[n * cols_k..(n + 1) * cols_k];
            for (d, &xv) in dst.iter_mut().zip(x_row.iter()) {
                *d += dl_dy * f64::from(xv);
            }
        }
    }
    Ok(grad_w.into_iter().map(|v| v as f32).collect())
}

/// Executes four-arm disk-reloaded comparison (`recovery.compare.v1`, `Q39`) under deadline control.
pub fn run_four_arm_recovery_comparison(
    arms: &[ArmEvalReceipt],
    eval_split_name: &str,
    timeout_guard: &mut RecoveryTimeoutCleanupGuard,
) -> CoreResult<RecoveryComparisonReport> {
    timeout_guard.check_deadline("recovery.compare.v1")?;
    compare_four_arms(arms, eval_split_name)
}

/// A->B modular supernet handoff & standalone subnet extraction driver (`Q41`).
#[derive(Clone, Debug)]
pub struct SupernetHandoffDriver {
    pub manifest: AHandoffManifest,
}

impl SupernetHandoffDriver {
    /// Validates and binds an [`AHandoffManifest`] (`tv-handoff/v1`).
    pub fn new(manifest: AHandoffManifest) -> CoreResult<Self> {
        manifest.validate()?;
        Ok(Self { manifest })
    }

    /// Validates one B-side supernet training sample against `approved_variants`,
    /// `allowed_subnet_combinations`, and `unseen_combination_ids` (`Q41`).
    pub fn validate_training_step(
        &self,
        combination_id: &str,
        selected_variants: &[(String, Digest)],
        timeout_guard: &mut RecoveryTimeoutCleanupGuard,
    ) -> CoreResult<()> {
        timeout_guard.check_deadline("supernet_handoff_train_step")?;
        self.manifest
            .validate_supernet_training_sample(combination_id, selected_variants)
    }

    /// Extracts a parent-free Standalone `TVQPACK` subnet package, optionally deletes the parent
    /// supernet directory before verification, and verifies 100% standalone operation without parent.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_and_verify_standalone_subnet(
        &self,
        supernet_package_dir: &Path,
        selected_variants: &[(String, Digest)],
        out_subnet_dir: &Path,
        supported_caps: &BTreeSet<String>,
        trusted_pubkeys: &BTreeMap<String, [u8; 32]>,
        remove_parent_before_verify: bool,
        timeout_guard: &mut RecoveryTimeoutCleanupGuard,
    ) -> CoreResult<Digest> {
        timeout_guard.check_deadline("supernet_extract_standalone")?;
        let sealed = extract_standalone_subnet_package(
            &self.manifest,
            supernet_package_dir,
            selected_variants,
            out_subnet_dir,
            supported_caps,
            trusted_pubkeys,
            Some(timeout_guard.cancel_token()),
        )?;
        if remove_parent_before_verify && supernet_package_dir.exists() {
            fs::remove_dir_all(supernet_package_dir).map_err(|e| {
                CoreError::IoError(format!(
                    "failed removing parent supernet {}: {e}",
                    supernet_package_dir.display()
                ))
            })?;
        }
        timeout_guard.check_deadline("supernet_verify_standalone")?;
        let verified_root = verify_standalone_subnet_without_parent(
            out_subnet_dir,
            selected_variants,
            supported_caps,
            trusted_pubkeys,
            Some(timeout_guard.cancel_token()),
        )?;
        if verified_root != sealed.root_digest {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "SupernetHandoffDriver::extract_and_verify_standalone_subnet",
                "verified standalone subnet root_digest mismatch",
            ));
        }
        Ok(verified_root)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn t_q39_driver_qat_and_four_arm_pos() {
        let base_segs = BTreeMap::from([("blk.0.base".to_owned(), vec![1_u8, 2, 3, 4, 5, 6])]);
        let whitelist = BTreeSet::from(["lm_head.weight".to_owned()]);
        let guard = FrozenBaseGuard::from_raw_segments(
            BaseSourceKind::SignedTvqpack,
            &base_segs,
            whitelist,
        )
        .unwrap();

        let init_w: Vec<f32> = vec![
            0.2, -0.3, 0.4, -0.1, -0.4, 0.2, 0.1, 0.3, 0.1, 0.5, -0.2, -0.3, -0.2, -0.1, 0.3, 0.2,
        ];
        let x_train: Vec<f32> = vec![1.0, -0.5, 0.8, -0.3, -0.7, 0.9, -0.4, 0.6];
        let targets = [0_usize, 2_usize];
        let cfg = QuantRecoveryTrainConfig::default_4bit(12);
        let mut timeout =
            RecoveryTimeoutCleanupGuard::new(MAX_V100_RECOVERY_SECS, CancelToken::new()).unwrap();

        let outcome = run_quant_recovery_qat_training(
            &init_w,
            4,
            4,
            &x_train,
            &targets,
            &cfg,
            &guard,
            "lm_head.weight",
            &base_segs,
            &mut timeout,
        )
        .unwrap();
        assert_eq!(outcome.steps_executed, 12);
        assert!(outcome.base_verified_unchanged);
        assert!(
            outcome.final_proxy_nll < outcome.initial_proxy_nll,
            "expected QAT recovery to lower proxy NLL: {} -> {}",
            outcome.initial_proxy_nll,
            outcome.final_proxy_nll
        );

        let split_sha = Digest::hash_domain("split", b"dev_select");
        let mk_arm = |arm: RecoveryArmKind, pid: u32, nll: f64, kl: f64| ArmEvalReceipt {
            arm,
            reload_source: ReloadSourceKind::SubprocessDiskTvqpack,
            subprocess_pid: Some(pid),
            package_root_digest: Digest::hash_domain("pkg", &[arm.tag()]),
            dev_select_split_sha256: split_sha,
            proxy_nll: Some(nll),
            reloaded_nll: nll,
            kl_vs_master: kl,
            top1_agree: 0.95,
            code_exec_pass_rate: 0.9,
        };
        let arms = [
            mk_arm(RecoveryArmKind::MasterBaseline, 1001, 0.80, 0.0),
            mk_arm(RecoveryArmKind::UnrecoveredPtq, 1002, 1.40, 0.35),
            mk_arm(RecoveryArmKind::ShortBudgetControl, 1003, 1.15, 0.18),
            mk_arm(RecoveryArmKind::FullRecovered, 1004, 0.95, 0.06),
        ];
        let report = run_four_arm_recovery_comparison(&arms, "dev_select", &mut timeout).unwrap();
        assert!(report.net_reloaded_nll_gain > 0.0);
        timeout.mark_committed();
    }

    #[test]
    fn t_q39_driver_timeout_cleanup_and_guards_neg() {
        // 1. Timeout > MAX_V100_RECOVERY_SECS (1800) rejected -> BudgetInfeasible (exit 61).
        let cap_err =
            RecoveryTimeoutCleanupGuard::new(MAX_V100_RECOVERY_SECS + 1, CancelToken::new())
                .unwrap_err();
        assert_eq!(cap_err.quant_code(), Some(QuantErrorCode::BudgetInfeasible));
        assert_eq!(cap_err.cli_exit_code(), 61);

        // 2. Expired deadline triggers automatic cleanup of uncommitted staging path!
        let stage_dir =
            std::env::temp_dir().join(format!("tv_q39_timeout_cleanup_{}", std::process::id()));
        let _ = fs::remove_dir_all(&stage_dir);
        fs::create_dir_all(&stage_dir).unwrap();
        let sentinel = stage_dir.join("staging.tmp");
        fs::write(&sentinel, b"uncommitted").unwrap();
        assert!(sentinel.exists());

        let mut guard =
            RecoveryTimeoutCleanupGuard::with_duration(Duration::from_nanos(1), CancelToken::new())
                .unwrap();
        guard.register_cleanup_path(stage_dir.clone());
        std::thread::sleep(Duration::from_millis(2));
        let timeout_err = guard.check_deadline("test_stage").unwrap_err();
        assert!(matches!(timeout_err, CoreError::Cancelled(_)));
        assert!(guard.timed_out());
        assert!(
            !stage_dir.exists(),
            "timeout cleanup must remove staging dir"
        );

        // 3. Bare GGUF base rejected with LossyNotAuthorized (exit 59).
        let gguf_err = guard_base_source_for_training(BaseSourceKind::BareGguf).unwrap_err();
        assert_eq!(
            gguf_err.quant_code(),
            Some(QuantErrorCode::LossyNotAuthorized)
        );
        assert_eq!(gguf_err.cli_exit_code(), 59);
    }
}
