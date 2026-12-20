//! Full Recovery & Reload Loop (`A4.09`):
//! supports `R0` (unrecovered baseline), `R1` (short screening on down-proj / router correction),
//! and `R2` (extended whitelist: down-proj, router, optional LoRA/bridge/MTP) with strict frozen-tensor
//! byte-identity checks, dev/protected early stopping, re-pack/re-quantize delivery reload evaluation,
//! and automatic fallback to `R0` if delivery evaluation fails to improve (never substituting float eval!).

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_trainer_checkpoint::{hex_lower, sha256_bytes};

/// Provenance tag distinguishing real teacher/student KL recovery from synthetic demo paths (`TV-07`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryMeasurementProvenance {
    /// Real teacher/student softmax-distribution KL divergence trained strictly on `train` split
    /// and evaluated/selected strictly on disjoint `dev` split.
    RealTeacherStudentKl,
    /// Legacy synthetic linear-MSE demo path (`is_synthetic: true`; NEVER real KL or real teacher measurement).
    SyntheticDemo,
}

/// Recovery training stage (`A4.09`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryStage {
    /// Unrecovered baseline (zero training steps; always retained as fallback candidate).
    R0Unrecovered,
    /// Short screening restricted to down-proj and/or router correction.
    R1ShortScreening,
    /// Extended recovery over frozen dev winner whitelist (down-proj, router, optional LoRA/bridge/MTP).
    R2ExtendedRecovery,
}

/// Architectural role of each tensor in a pruned/edited model undergoing recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryTensorRole {
    DownProj,
    RouterCorrection,
    LoraAdapter,
    Bridge,
    MtpHead,
    /// Read-only quantized base payload — MUST remain byte-identical!
    QuantizedBaseWeight,
    /// Read-only frozen stem/attention weight — MUST remain byte-identical!
    FrozenStem,
}

/// Explicit parameter-role whitelist enforced at every step of recovery training.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoveryWhitelist {
    pub allow_down_proj: bool,
    pub allow_router_correction: bool,
    pub allow_lora_adapter: bool,
    pub allow_bridge: bool,
    pub allow_mtp_head: bool,
}

impl RecoveryWhitelist {
    #[must_use]
    pub const fn r0_empty() -> Self {
        Self {
            allow_down_proj: false,
            allow_router_correction: false,
            allow_lora_adapter: false,
            allow_bridge: false,
            allow_mtp_head: false,
        }
    }

    #[must_use]
    pub const fn r1_screening(down_proj: bool, router_correction: bool) -> Self {
        Self {
            allow_down_proj: down_proj,
            allow_router_correction: router_correction,
            allow_lora_adapter: false,
            allow_bridge: false,
            allow_mtp_head: false,
        }
    }

    #[must_use]
    pub const fn r2_extended(lora: bool, bridge: bool, mtp: bool) -> Self {
        Self {
            allow_down_proj: true,
            allow_router_correction: true,
            allow_lora_adapter: lora,
            allow_bridge: bridge,
            allow_mtp_head: mtp,
        }
    }

    #[must_use]
    pub const fn allows(&self, role: RecoveryTensorRole) -> bool {
        match role {
            RecoveryTensorRole::DownProj => self.allow_down_proj,
            RecoveryTensorRole::RouterCorrection => self.allow_router_correction,
            RecoveryTensorRole::LoraAdapter => self.allow_lora_adapter,
            RecoveryTensorRole::Bridge => self.allow_bridge,
            RecoveryTensorRole::MtpHead => self.allow_mtp_head,
            RecoveryTensorRole::QuantizedBaseWeight | RecoveryTensorRole::FrozenStem => false,
        }
    }
}

/// Delivery quantization & packing target used for independent reload evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryQuantFormat {
    /// Symmetric per-tensor Q8_0-style 8-bit integer packing with FP32 scale.
    Int8Symmetric,
    /// Symmetric 4-bit Q4_0-style group-4 packing with FP32 scale per block.
    Int4Block4,
    /// Unquantized FP32 delivery (exact copy).
    Fp32Reference,
}

/// Quantized/repacked delivery payload produced from FP32 training weights and reloaded independently.
#[derive(Clone, Debug, PartialEq)]
pub struct RepackedDeliveryArtifact {
    pub format: DeliveryQuantFormat,
    pub content_tag: u64,
    pub reloaded_weights: BTreeMap<ParamId, Vec<f32>>,
}

/// Re-packs and re-quantizes weights into the target delivery format, then decodes/reloads them
/// so delivery evaluation reflects genuine quantization/repack distortion!
pub fn repack_and_reload_delivery(
    weights: &BTreeMap<ParamId, Vec<f32>>,
    format: DeliveryQuantFormat,
) -> CoreResult<RepackedDeliveryArtifact> {
    let mut reloaded = BTreeMap::new();
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for (&pid, vals) in weights {
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite weight cannot be repacked for delivery",
            ));
        }
        let decoded = match format {
            DeliveryQuantFormat::Fp32Reference => vals.clone(),
            DeliveryQuantFormat::Int8Symmetric => {
                quant_dequant_symmetric(vals, 127.0, vals.len().max(1))
            }
            DeliveryQuantFormat::Int4Block4 => quant_dequant_symmetric(vals, 7.0, 4),
        };
        for &v in &decoded {
            for b in v.to_bits().to_le_bytes() {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
        }
        reloaded.insert(pid, decoded);
    }
    Ok(RepackedDeliveryArtifact {
        format,
        content_tag: hash,
        reloaded_weights: reloaded,
    })
}

fn quant_dequant_symmetric(vals: &[f32], qmax: f32, block_size: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(vals.len());
    for block in vals.chunks(block_size.max(1)) {
        let max_abs = block.iter().fold(0.0_f32, |a, &v| a.max(v.abs()));
        if max_abs == 0.0 {
            out.extend(std::iter::repeat_n(0.0_f32, block.len()));
            continue;
        }
        let scale = max_abs / qmax;
        for &v in block {
            let q = (v / scale).round().clamp(-qmax, qmax);
            out.push(q * scale);
        }
    }
    out
}

/// Evaluation receipt distinguishing reloaded delivery metrics from training float-only metrics,
/// and separating real teacher-student KL from synthetic demo measurements (`TV-07`)!
#[derive(Clone, Debug, PartialEq)]
pub struct RecoveryEvalReceipt {
    pub stage: RecoveryStage,
    /// MUST be `true` for candidate selection; float-only evals (`false`) are strictly rejected!
    pub is_reloaded_delivery_eval: bool,
    pub delivery_format: DeliveryQuantFormat,
    pub delivery_content_tag: u64,
    pub dev_kl_to_teacher: f64,
    pub protected_domain_loss: f64,
    /// Explicit provenance tag separating real KL distillation from synthetic demo helpers.
    pub provenance: RecoveryMeasurementProvenance,
    /// `true` for legacy synthetic demo helpers; `false` ONLY for real teacher/student KL runs.
    pub is_synthetic: bool,
}

/// Selects between `R0` and a recovered candidate strictly on RELOADED delivery evaluation!
/// Rejects float-only substitution (`is_reloaded_delivery_eval == false`), rejects mixing
/// real KL with synthetic demo receipts, and falls back to `R0` if delivery KL does not improve
/// or protected domain violates `max_protected_loss`!
pub fn select_recovery_candidate_on_delivery(
    r0_delivery: &RecoveryEvalReceipt,
    candidate_delivery: &RecoveryEvalReceipt,
    max_protected_loss: f64,
    min_improvement_eps: f64,
) -> CoreResult<(RecoveryStage, bool)> {
    if !r0_delivery.is_reloaded_delivery_eval || !candidate_delivery.is_reloaded_delivery_eval {
        return Err(CoreError::Config(
            "float-only evaluation cannot substitute for reloaded delivery evaluation",
        ));
    }
    if r0_delivery.is_synthetic != candidate_delivery.is_synthetic
        || r0_delivery.provenance != candidate_delivery.provenance
    {
        return Err(CoreError::Config(
            "cannot mix real KL and synthetic demo evaluation receipts",
        ));
    }
    if r0_delivery.delivery_format != candidate_delivery.delivery_format {
        return Err(CoreError::Config(
            "R0 and candidate must be evaluated in the same delivery format",
        ));
    }
    if !candidate_delivery.dev_kl_to_teacher.is_finite()
        || !candidate_delivery.protected_domain_loss.is_finite()
    {
        return Ok((RecoveryStage::R0Unrecovered, true));
    }
    let protected_ok = candidate_delivery.protected_domain_loss <= max_protected_loss;
    let improved =
        candidate_delivery.dev_kl_to_teacher + min_improvement_eps < r0_delivery.dev_kl_to_teacher;
    if protected_ok && improved {
        Ok((candidate_delivery.stage, false))
    } else {
        Ok((RecoveryStage::R0Unrecovered, true))
    }
}

/// Strict real-KL variant of [`select_recovery_candidate_on_delivery`] that rejects any
/// `SyntheticDemo` (`is_synthetic == true`) receipt (`TV-07`).
pub fn select_real_recovery_candidate_on_delivery(
    r0_delivery: &RecoveryEvalReceipt,
    candidate_delivery: &RecoveryEvalReceipt,
    max_protected_loss: f64,
    min_improvement_eps: f64,
) -> CoreResult<(RecoveryStage, bool)> {
    if r0_delivery.is_synthetic
        || candidate_delivery.is_synthetic
        || r0_delivery.provenance != RecoveryMeasurementProvenance::RealTeacherStudentKl
        || candidate_delivery.provenance != RecoveryMeasurementProvenance::RealTeacherStudentKl
    {
        return Err(CoreError::Config(
            "synthetic demo receipts cannot be used as real teacher/student KL selection measurements",
        ));
    }
    select_recovery_candidate_on_delivery(
        r0_delivery,
        candidate_delivery,
        max_protected_loss,
        min_improvement_eps,
    )
}

/// Complete report returned by [`RecoveryTrainer::run_real_recovery_and_reload`] and
/// [`RecoveryTrainer::run_recovery_and_reload`].
#[derive(Clone, Debug, PartialEq)]
pub struct RecoveryRunOutcome {
    pub requested_stage: RecoveryStage,
    pub selected_stage: RecoveryStage,
    pub fell_back_to_r0: bool,
    pub steps_executed: usize,
    pub early_stop_reason: Option<&'static str>,
    pub teacher_self_loss: f64,
    pub r0_delivery_eval: RecoveryEvalReceipt,
    pub candidate_float_eval: RecoveryEvalReceipt,
    pub candidate_delivery_eval: RecoveryEvalReceipt,
    pub selected_weights: BTreeMap<ParamId, Vec<f32>>,
    pub provenance: RecoveryMeasurementProvenance,
    pub is_synthetic: bool,
    pub tokens_processed: u64,
}

/// One tokenized example for real teacher-student KL recovery distillation (`TV-07`).
#[derive(Clone, Debug, PartialEq)]
pub struct RealRecoveryExample {
    /// Unique identifier enforcing strict train/dev/protected split disjointness.
    pub example_id: String,
    /// Input feature/activation vector of length `input_dim`.
    pub input: Vec<f32>,
    /// Real token count accounted toward the fixed recovery token budget.
    pub token_count: u64,
    /// Optional precomputed real teacher logits (`[vocab_size]`).
    /// If `None`, teacher logits are evaluated from `teacher_weights` on `input`.
    pub teacher_logits: Option<Vec<f32>>,
}

/// Strictly split dataset for real teacher-student KL recovery (`TV-07`):
/// gradient updates consume ONLY `train_examples`; early stopping and candidate selection
/// consume ONLY disjoint `dev_examples` and `protected_examples`.
#[derive(Clone, Debug, PartialEq)]
pub struct RealRecoveryDataset {
    pub vocab_size: usize,
    pub input_dim: usize,
    pub train_split_name: String,
    pub dev_split_name: String,
    pub train_examples: Vec<RealRecoveryExample>,
    pub dev_examples: Vec<RealRecoveryExample>,
    pub protected_examples: Vec<RealRecoveryExample>,
}

impl RealRecoveryDataset {
    /// Validates shapes, finiteness, positive token counts, distinct split names,
    /// and strict ID + input disjointness between `train_examples` and `dev_examples`/`protected_examples`.
    pub fn validate(&self) -> CoreResult<()> {
        if self.vocab_size < 2 || self.input_dim == 0 {
            return Err(CoreError::Config(
                "RealRecoveryDataset requires vocab_size >= 2 and input_dim >= 1",
            ));
        }
        if self.train_split_name.trim().is_empty() || self.dev_split_name.trim().is_empty() {
            return Err(CoreError::Config(
                "RealRecoveryDataset split names cannot be empty",
            ));
        }
        if self
            .train_split_name
            .trim()
            .eq_ignore_ascii_case(self.dev_split_name.trim())
        {
            return Err(CoreError::Config(
                "train-as-dev rejected: train_split_name and dev_split_name must be distinct",
            ));
        }
        if self.train_examples.is_empty()
            || self.dev_examples.is_empty()
            || self.protected_examples.is_empty()
        {
            return Err(CoreError::Config(
                "RealRecoveryDataset requires non-empty train, dev, and protected splits",
            ));
        }
        let mut train_ids = BTreeSet::new();
        let mut train_input_digests = BTreeSet::new();
        for ex in &self.train_examples {
            validate_recovery_example(ex, self.vocab_size, self.input_dim)?;
            if !train_ids.insert(ex.example_id.as_str()) {
                return Err(CoreError::Config("duplicate example_id in train_examples"));
            }
            train_input_digests.insert(f32_vec_fingerprint(&ex.input));
        }
        let mut dev_ids = BTreeSet::new();
        for ex in &self.dev_examples {
            validate_recovery_example(ex, self.vocab_size, self.input_dim)?;
            if !dev_ids.insert(ex.example_id.as_str()) {
                return Err(CoreError::Config("duplicate example_id in dev_examples"));
            }
            if train_ids.contains(ex.example_id.as_str()) {
                return Err(CoreError::Config(
                    "train/dev leakage detected: example_id appears in both train and dev",
                ));
            }
            if train_input_digests.contains(&f32_vec_fingerprint(&ex.input)) {
                return Err(CoreError::Config(
                    "train/dev leakage detected: verbatim train input appears in dev split",
                ));
            }
        }
        let mut prot_ids = BTreeSet::new();
        for ex in &self.protected_examples {
            validate_recovery_example(ex, self.vocab_size, self.input_dim)?;
            if !prot_ids.insert(ex.example_id.as_str()) {
                return Err(CoreError::Config(
                    "duplicate example_id in protected_examples",
                ));
            }
            if train_ids.contains(ex.example_id.as_str()) {
                return Err(CoreError::Config(
                    "train/protected leakage detected: example_id appears in both splits",
                ));
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn train_tokens_per_epoch(&self) -> u64 {
        self.train_examples.iter().map(|e| e.token_count).sum()
    }

    #[must_use]
    pub fn dev_tokens(&self) -> u64 {
        self.dev_examples.iter().map(|e| e.token_count).sum()
    }

    #[must_use]
    pub fn protected_tokens(&self) -> u64 {
        self.protected_examples.iter().map(|e| e.token_count).sum()
    }
}

/// Telemetry from one real teacher-student KL recovery gradient step (`TV-07`).
#[derive(Clone, Debug, PartialEq)]
pub struct RealRecoveryStepReceipt {
    pub train_kl: f64,
    pub tokens_consumed: u64,
    pub grad_l2_norm: f64,
    pub updated_param_ids: Vec<ParamId>,
}

/// One evaluated `(scheme, seed)` candidate for deterministic seed-order-independent selection (`TV-07`).
#[derive(Clone, Debug, PartialEq)]
pub struct RecoveryCandidateRecord {
    pub scheme_name: String,
    pub seed: u64,
    pub is_r0_baseline: bool,
    pub eligible: bool,
    pub fell_back_to_r0: bool,
    pub delivery_eval: RecoveryEvalReceipt,
    pub selected_weights: BTreeMap<ParamId, Vec<f32>>,
}

/// Computes numerically stabilized softmax probabilities `softmax(logits / temp)` in `f64`.
pub fn softmax_probs_f64(logits: &[f32], temp: f32) -> CoreResult<Vec<f64>> {
    let log_p = log_softmax_f64(logits, temp)?;
    Ok(log_p.into_iter().map(f64::exp).collect())
}

/// Computes real teacher/student forward KL divergence:
/// `KL(P_T || P_S) = sum_i p_t[i] * (ln p_t[i] - ln p_s[i])`, strictly `>= 0.0` (`TV-07`).
pub fn try_real_softmax_kl(
    teacher_logits: &[f32],
    student_logits: &[f32],
    temp: f32,
) -> CoreResult<f64> {
    if teacher_logits.is_empty() || teacher_logits.len() != student_logits.len() {
        return Err(CoreError::InvalidLayout(
            "real_softmax_kl requires non-empty equal-length teacher and student logits",
        ));
    }
    let log_pt = log_softmax_f64(teacher_logits, temp)?;
    let log_ps = log_softmax_f64(student_logits, temp)?;
    let mut kl = 0.0_f64;
    for (&lpt, &lps) in log_pt.iter().zip(&log_ps) {
        let pt = lpt.exp();
        kl += pt * (lpt - lps);
    }
    if !kl.is_finite() {
        return Err(CoreError::NumericalFault(
            "non-finite real_softmax_kl result",
        ));
    }
    Ok(kl.max(0.0_f64))
}

/// Computes real teacher/student forward KL divergence `sum_i p_t[i] * (ln p_t[i] - ln p_s[i])`
/// with temperature `temp` (`>= 0.0` for all valid finite inputs; `NaN` on invalid inputs) (`TV-07`).
#[must_use]
pub fn real_softmax_kl(teacher_logits: &[f32], student_logits: &[f32], temp: f32) -> f64 {
    try_real_softmax_kl(teacher_logits, student_logits, temp).unwrap_or(f64::NAN)
}

/// Evaluates linear logit projection `z[v] = sum_p sum_d W_p[v * input_dim + d] * x[d]`.
pub fn eval_logit_projection(
    weights: &BTreeMap<ParamId, Vec<f32>>,
    input: &[f32],
    vocab_size: usize,
    input_dim: usize,
) -> CoreResult<Vec<f32>> {
    if vocab_size < 2 || input_dim == 0 || input.len() != input_dim {
        return Err(CoreError::InvalidLayout(
            "eval_logit_projection shape mismatch",
        ));
    }
    let expected_len = vocab_size
        .checked_mul(input_dim)
        .ok_or(CoreError::InvalidLayout("logit projection size overflow"))?;
    let mut logits_f64 = vec![0.0_f64; vocab_size];
    for w in weights.values() {
        if w.len() != expected_len {
            return Err(CoreError::InvalidLayout(
                "weight tensor length must equal vocab_size * input_dim for logit projection",
            ));
        }
        for (v, slot) in logits_f64.iter_mut().enumerate() {
            let row = &w[v * input_dim..(v + 1) * input_dim];
            let mut acc = 0.0_f64;
            for (&wij, &xj) in row.iter().zip(input) {
                if !wij.is_finite() {
                    return Err(CoreError::NumericalFault(
                        "non-finite weight in logit projection",
                    ));
                }
                acc += f64::from(wij) * f64::from(xj);
            }
            *slot += acc;
        }
    }
    let mut out = Vec::with_capacity(vocab_size);
    for v in logits_f64 {
        let f = v as f32;
        if !f.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite logit in logit projection",
            ));
        }
        out.push(f);
    }
    Ok(out)
}

/// Evaluates token-weighted mean real softmax KL over `examples`, returning `(mean_kl, total_tokens)`.
pub fn eval_real_recovery_kl(
    weights: &BTreeMap<ParamId, Vec<f32>>,
    teacher_weights: Option<&BTreeMap<ParamId, Vec<f32>>>,
    examples: &[RealRecoveryExample],
    vocab_size: usize,
    input_dim: usize,
    temperature: f32,
) -> CoreResult<(f64, u64)> {
    if examples.is_empty() {
        return Err(CoreError::Config(
            "eval_real_recovery_kl requires non-empty examples",
        ));
    }
    let mut total_tokens = 0_u64;
    let mut weighted_kl = 0.0_f64;
    for ex in examples {
        let student_logits = eval_logit_projection(weights, &ex.input, vocab_size, input_dim)?;
        let teacher_logits = resolve_teacher_logits(ex, teacher_weights, vocab_size, input_dim)?;
        let kl = try_real_softmax_kl(&teacher_logits, &student_logits, temperature)?;
        weighted_kl += kl * (ex.token_count as f64);
        total_tokens = total_tokens.saturating_add(ex.token_count);
    }
    if total_tokens == 0 {
        return Err(CoreError::Config(
            "eval_real_recovery_kl total_tokens must be > 0",
        ));
    }
    Ok((weighted_kl / (total_tokens as f64), total_tokens))
}

/// Executes ONE real teacher-student KL recovery step strictly on `train_examples` (NEVER dev!),
/// computing exact analytical softmax-KL gradients `dKL/dW_p[v, d] = (w_ex / T) * (p_s[v] - p_t[v]) * x[d]`,
/// updating ONLY whitelisted roles, and verifying bit-identity of EVERY frozen tensor (`TV-07`).
#[allow(clippy::too_many_arguments)]
pub fn run_real_recovery_step(
    working_weights: &mut BTreeMap<ParamId, Vec<f32>>,
    roles: &BTreeMap<ParamId, RecoveryTensorRole>,
    whitelist: &RecoveryWhitelist,
    teacher_weights: Option<&BTreeMap<ParamId, Vec<f32>>>,
    train_examples: &[RealRecoveryExample],
    vocab_size: usize,
    input_dim: usize,
    temperature: f32,
    lr: f32,
    gradient_sign_override: f32,
) -> CoreResult<RealRecoveryStepReceipt> {
    if train_examples.is_empty() {
        return Err(CoreError::Config(
            "run_real_recovery_step requires non-empty train_examples",
        ));
    }
    if !temperature.is_finite() || temperature <= 0.0 || !lr.is_finite() || lr <= 0.0 {
        return Err(CoreError::Config(
            "temperature and lr must be finite and positive",
        ));
    }
    if !gradient_sign_override.is_finite() {
        return Err(CoreError::Config("gradient_sign_override must be finite"));
    }
    let expected_len = vocab_size
        .checked_mul(input_dim)
        .ok_or(CoreError::InvalidLayout("recovery weight size overflow"))?;
    for (&pid, w) in working_weights.iter() {
        if !roles.contains_key(&pid) || w.len() != expected_len {
            return Err(CoreError::InvalidLayout(
                "recovery weight role/shape mismatch",
            ));
        }
    }
    let frozen_snapshots: BTreeMap<ParamId, Vec<u32>> = working_weights
        .iter()
        .filter(|(pid, _)| !whitelist.allows(roles[pid]))
        .map(|(&pid, w)| (pid, w.iter().map(|v| v.to_bits()).collect()))
        .collect();

    let total_tokens: u64 = train_examples.iter().map(|e| e.token_count).sum();
    if total_tokens == 0 {
        return Err(CoreError::Config(
            "train_examples total token_count must be > 0",
        ));
    }
    let inv_t = 1.0_f64 / f64::from(temperature);
    let mut shared_grad_f64 = vec![0.0_f64; expected_len];
    let mut weighted_kl = 0.0_f64;

    for ex in train_examples {
        let student_logits =
            eval_logit_projection(working_weights, &ex.input, vocab_size, input_dim)?;
        let teacher_logits = resolve_teacher_logits(ex, teacher_weights, vocab_size, input_dim)?;
        let kl = try_real_softmax_kl(&teacher_logits, &student_logits, temperature)?;
        let pt = softmax_probs_f64(&teacher_logits, temperature)?;
        let ps = softmax_probs_f64(&student_logits, temperature)?;
        let ex_weight = (ex.token_count as f64) / (total_tokens as f64);
        weighted_kl += kl * ex_weight;

        for v in 0..vocab_size {
            let dz = ex_weight * (ps[v] - pt[v]) * inv_t * f64::from(gradient_sign_override);
            let row_off = v * input_dim;
            for d in 0..input_dim {
                shared_grad_f64[row_off + d] += dz * f64::from(ex.input[d]);
            }
        }
    }

    let mut updated_param_ids = Vec::new();
    let mut grad_sq = 0.0_f64;
    for (&pid, w) in working_weights.iter_mut() {
        if !whitelist.allows(roles[&pid]) {
            continue;
        }
        updated_param_ids.push(pid);
        for (wi, &gi) in w.iter_mut().zip(&shared_grad_f64) {
            grad_sq += gi * gi;
            let next_w = (f64::from(*wi) - f64::from(lr) * gi) as f32;
            if !next_w.is_finite() {
                return Err(CoreError::NumericalFault(
                    "non-finite weight update in real recovery step",
                ));
            }
            *wi = next_w;
        }
    }

    for (&pid, expected_bits) in &frozen_snapshots {
        let cur_bits: Vec<u32> = working_weights[&pid].iter().map(|v| v.to_bits()).collect();
        if cur_bits != *expected_bits {
            return Err(CoreError::NumericalFault(
                "whitelist violation: frozen tensor mutated during real KL recovery",
            ));
        }
    }

    Ok(RealRecoveryStepReceipt {
        train_kl: weighted_kl,
        tokens_consumed: total_tokens,
        grad_l2_norm: grad_sq.sqrt(),
        updated_param_ids,
    })
}

/// Canonical IEEE-754 total-order key for `dev_kl` sorting (`-0.0 == +0.0`, non-finite sorts last) (`TV-07`).
#[must_use]
pub fn dev_kl_sort_bits(kl: f64) -> u64 {
    if !kl.is_finite() {
        u64::MAX
    } else if kl == 0.0 {
        0.0_f64.to_bits()
    } else if kl.is_sign_negative() {
        !kl.to_bits()
    } else {
        kl.to_bits()
    }
}

/// Deterministic SHA-256 hex digest over canonical `ParamId` order and IEEE-754 weight bit patterns (`TV-07`).
#[must_use]
pub fn weights_sha256_hex(weights: &BTreeMap<ParamId, Vec<f32>>) -> String {
    let mut buf = Vec::new();
    buf.extend_from_slice(&(weights.len() as u32).to_le_bytes());
    for (&pid, vals) in weights {
        buf.extend_from_slice(&pid.0.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u32).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    hex_lower(&sha256_bytes(&buf))
}

/// Deterministically selects the winning `(scheme, seed)` candidate strictly independent of input
/// or seed order by sorting on `(dev_kl_bits, scheme_name, seed)` (`TV-07`).
pub fn select_best_recovery_candidate_deterministic(
    candidates: &[RecoveryCandidateRecord],
    require_real_kl: bool,
) -> CoreResult<&RecoveryCandidateRecord> {
    if candidates.is_empty() {
        return Err(CoreError::Config(
            "cannot select winner from empty candidate list",
        ));
    }
    for c in candidates {
        if !c.delivery_eval.is_reloaded_delivery_eval {
            return Err(CoreError::Config(
                "float-only evaluation cannot participate in deterministic candidate selection",
            ));
        }
        if require_real_kl
            && (c.delivery_eval.is_synthetic
                || c.delivery_eval.provenance
                    != RecoveryMeasurementProvenance::RealTeacherStudentKl)
        {
            return Err(CoreError::Config(
                "synthetic demo candidate rejected when require_real_kl is enabled",
            ));
        }
    }

    let cmp_cand = |a: &&RecoveryCandidateRecord, b: &&RecoveryCandidateRecord| {
        (
            dev_kl_sort_bits(a.delivery_eval.dev_kl_to_teacher),
            a.scheme_name.as_str(),
            a.seed,
        )
            .cmp(&(
                dev_kl_sort_bits(b.delivery_eval.dev_kl_to_teacher),
                b.scheme_name.as_str(),
                b.seed,
            ))
    };

    let best_r0 = candidates
        .iter()
        .filter(|c| c.is_r0_baseline)
        .min_by(cmp_cand);

    let best_non_r0 = candidates
        .iter()
        .filter(|c| {
            c.eligible
                && !c.is_r0_baseline
                && !c.fell_back_to_r0
                && c.delivery_eval.dev_kl_to_teacher.is_finite()
        })
        .min_by(cmp_cand);

    match (best_non_r0, best_r0) {
        (Some(cand), Some(r0)) => {
            if cand.delivery_eval.dev_kl_to_teacher + 1e-9 < r0.delivery_eval.dev_kl_to_teacher {
                Ok(cand)
            } else {
                Ok(r0)
            }
        }
        (Some(cand), None) => Ok(cand),
        (None, Some(r0)) => Ok(r0),
        (None, None) => candidates
            .iter()
            .min_by(cmp_cand)
            .ok_or(CoreError::Config("no candidate available")),
    }
}

/// Deterministically selects the best seed record for `scheme_name` strictly independent of
/// seed order by sorting on `(dev_kl_bits, scheme_name, seed)` (`TV-07`).
pub fn select_best_seed_for_scheme_deterministic<'a>(
    candidates: &'a [RecoveryCandidateRecord],
    scheme_name: &str,
) -> CoreResult<&'a RecoveryCandidateRecord> {
    let mut matching: Vec<&RecoveryCandidateRecord> = candidates
        .iter()
        .filter(|c| c.scheme_name == scheme_name)
        .collect();
    if matching.is_empty() {
        return Err(CoreError::Config(
            "no candidate records found for requested scheme",
        ));
    }
    for c in &matching {
        if !c.delivery_eval.is_reloaded_delivery_eval {
            return Err(CoreError::Config(
                "float-only evaluation rejected in select_best_seed_for_scheme_deterministic",
            ));
        }
    }
    matching.sort_by(|a, b| {
        (
            dev_kl_sort_bits(a.delivery_eval.dev_kl_to_teacher),
            a.scheme_name.as_str(),
            a.seed,
        )
            .cmp(&(
                dev_kl_sort_bits(b.delivery_eval.dev_kl_to_teacher),
                b.scheme_name.as_str(),
                b.seed,
            ))
    });
    Ok(matching[0])
}

/// Recovery trainer enforcing whitelist immutability, dev/protected early stopping,
/// delivery repack-and-reload evaluation, and automatic `R0` fallback (`A4.09`).
#[derive(Clone, Debug)]
pub struct RecoveryTrainer {
    pub stage: RecoveryStage,
    pub whitelist: RecoveryWhitelist,
    pub delivery_format: DeliveryQuantFormat,
    pub max_protected_loss: f64,
    pub early_stop_patience: usize,
    pub lr: f32,
    pub max_steps: usize,
}

impl RecoveryTrainer {
    /// Runs REAL teacher-student KL recovery strictly training on `dataset.train_examples`
    /// under `token_budget`, evaluating early stopping and reloaded delivery selection strictly on
    /// disjoint `dataset.dev_examples` and `dataset.protected_examples` (`TV-07`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_real_recovery_and_reload(
        &self,
        r0_weights: &BTreeMap<ParamId, Vec<f32>>,
        roles: &BTreeMap<ParamId, RecoveryTensorRole>,
        teacher_weights: Option<&BTreeMap<ParamId, Vec<f32>>>,
        dataset: &RealRecoveryDataset,
        temperature: f32,
        token_budget: u64,
        gradient_sign_override: f32,
    ) -> CoreResult<RecoveryRunOutcome> {
        dataset.validate()?;
        if token_budget == 0 {
            return Err(CoreError::Config(
                "run_real_recovery_and_reload requires token_budget > 0",
            ));
        }
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(CoreError::Config("temperature must be finite and positive"));
        }
        if self.stage == RecoveryStage::R1ShortScreening
            && (self.whitelist.allow_lora_adapter
                || self.whitelist.allow_bridge
                || self.whitelist.allow_mtp_head)
        {
            return Err(CoreError::Config(
                "R1ShortScreening whitelist permits only down_proj and/or router_correction",
            ));
        }
        let expected_len = dataset.vocab_size * dataset.input_dim;
        for (&pid, w) in r0_weights {
            if !roles.contains_key(&pid) || w.len() != expected_len {
                return Err(CoreError::InvalidLayout(
                    "RecoveryTrainer role/shape mismatch for real KL recovery",
                ));
            }
        }
        if let Some(tw) = teacher_weights {
            for w in tw.values() {
                if w.len() != expected_len {
                    return Err(CoreError::InvalidLayout(
                        "teacher weight tensor length mismatch for real KL recovery",
                    ));
                }
            }
        }

        // 1. Evaluate R0 in RELOADED delivery format strictly on dev & protected splits!
        let r0_repacked = repack_and_reload_delivery(r0_weights, self.delivery_format)?;
        let (r0_dev_kl, _) = eval_real_recovery_kl(
            &r0_repacked.reloaded_weights,
            teacher_weights,
            &dataset.dev_examples,
            dataset.vocab_size,
            dataset.input_dim,
            temperature,
        )?;
        let (r0_prot_kl, _) = eval_real_recovery_kl(
            &r0_repacked.reloaded_weights,
            teacher_weights,
            &dataset.protected_examples,
            dataset.vocab_size,
            dataset.input_dim,
            temperature,
        )?;
        let r0_delivery_eval = RecoveryEvalReceipt {
            stage: RecoveryStage::R0Unrecovered,
            is_reloaded_delivery_eval: true,
            delivery_format: self.delivery_format,
            delivery_content_tag: r0_repacked.content_tag,
            dev_kl_to_teacher: r0_dev_kl,
            protected_domain_loss: r0_prot_kl,
            provenance: RecoveryMeasurementProvenance::RealTeacherStudentKl,
            is_synthetic: false,
        };
        let teacher_self_loss = if let Some(tw) = teacher_weights {
            eval_real_recovery_kl(
                tw,
                Some(tw),
                &dataset.dev_examples,
                dataset.vocab_size,
                dataset.input_dim,
                temperature,
            )?
            .0
        } else {
            0.0
        };

        // 2. Train strictly on train_examples under token_budget; evaluate ONLY on dev & protected!
        let mut working = r0_weights.clone();
        let (mut best_dev, _) = eval_real_recovery_kl(
            &working,
            teacher_weights,
            &dataset.dev_examples,
            dataset.vocab_size,
            dataset.input_dim,
            temperature,
        )?;
        let mut best_weights = working.clone();
        let mut stale_steps = 0_usize;
        let mut steps_executed = 0_usize;
        let mut tokens_processed = 0_u64;
        let mut early_stop_reason = None;

        if self.stage != RecoveryStage::R0Unrecovered {
            for _step in 0..self.max_steps {
                if tokens_processed >= token_budget {
                    early_stop_reason = Some("token_budget_exhausted");
                    break;
                }
                let remaining = token_budget - tokens_processed;
                let batch = select_train_batch_within_budget(&dataset.train_examples, remaining);
                if batch.is_empty() {
                    early_stop_reason = Some("token_budget_exhausted");
                    break;
                }
                let step_rec = run_real_recovery_step(
                    &mut working,
                    roles,
                    &self.whitelist,
                    teacher_weights,
                    &batch,
                    dataset.vocab_size,
                    dataset.input_dim,
                    temperature,
                    self.lr,
                    gradient_sign_override,
                )?;
                steps_executed += 1;
                tokens_processed = tokens_processed.saturating_add(step_rec.tokens_consumed);

                // Read-only evaluation on disjoint dev and protected splits!
                let (cur_dev, _) = eval_real_recovery_kl(
                    &working,
                    teacher_weights,
                    &dataset.dev_examples,
                    dataset.vocab_size,
                    dataset.input_dim,
                    temperature,
                )?;
                let (cur_prot, _) = eval_real_recovery_kl(
                    &working,
                    teacher_weights,
                    &dataset.protected_examples,
                    dataset.vocab_size,
                    dataset.input_dim,
                    temperature,
                )?;
                if cur_prot > self.max_protected_loss {
                    early_stop_reason = Some("protected_domain_violation");
                    break;
                }
                if cur_dev + 1e-9 < best_dev {
                    best_dev = cur_dev;
                    best_weights = working.clone();
                    stale_steps = 0;
                } else {
                    stale_steps += 1;
                    if stale_steps >= self.early_stop_patience {
                        early_stop_reason = Some("dev_patience_exhausted");
                        break;
                    }
                }
            }
        }

        // 3. Float-only diagnostic eval (NEVER used for selection!)
        let (float_dev_kl, _) = eval_real_recovery_kl(
            &best_weights,
            teacher_weights,
            &dataset.dev_examples,
            dataset.vocab_size,
            dataset.input_dim,
            temperature,
        )?;
        let (float_prot_kl, _) = eval_real_recovery_kl(
            &best_weights,
            teacher_weights,
            &dataset.protected_examples,
            dataset.vocab_size,
            dataset.input_dim,
            temperature,
        )?;
        let candidate_float_eval = RecoveryEvalReceipt {
            stage: self.stage,
            is_reloaded_delivery_eval: false,
            delivery_format: DeliveryQuantFormat::Fp32Reference,
            delivery_content_tag: 0,
            dev_kl_to_teacher: float_dev_kl,
            protected_domain_loss: float_prot_kl,
            provenance: RecoveryMeasurementProvenance::RealTeacherStudentKl,
            is_synthetic: false,
        };

        // 4. Repack, re-quantize, reload, and evaluate strictly on dev & protected splits!
        let cand_repacked = repack_and_reload_delivery(&best_weights, self.delivery_format)?;
        let (deliv_dev_kl, _) = eval_real_recovery_kl(
            &cand_repacked.reloaded_weights,
            teacher_weights,
            &dataset.dev_examples,
            dataset.vocab_size,
            dataset.input_dim,
            temperature,
        )?;
        let (deliv_prot_kl, _) = eval_real_recovery_kl(
            &cand_repacked.reloaded_weights,
            teacher_weights,
            &dataset.protected_examples,
            dataset.vocab_size,
            dataset.input_dim,
            temperature,
        )?;
        let candidate_delivery_eval = RecoveryEvalReceipt {
            stage: self.stage,
            is_reloaded_delivery_eval: true,
            delivery_format: self.delivery_format,
            delivery_content_tag: cand_repacked.content_tag,
            dev_kl_to_teacher: deliv_dev_kl,
            protected_domain_loss: deliv_prot_kl,
            provenance: RecoveryMeasurementProvenance::RealTeacherStudentKl,
            is_synthetic: false,
        };

        let (selected_stage, fell_back_to_r0) = select_real_recovery_candidate_on_delivery(
            &r0_delivery_eval,
            &candidate_delivery_eval,
            self.max_protected_loss,
            1e-6,
        )?;
        let selected_weights = if fell_back_to_r0 {
            r0_repacked.reloaded_weights
        } else {
            cand_repacked.reloaded_weights
        };

        Ok(RecoveryRunOutcome {
            requested_stage: self.stage,
            selected_stage,
            fell_back_to_r0,
            steps_executed,
            early_stop_reason,
            teacher_self_loss,
            r0_delivery_eval,
            candidate_float_eval,
            candidate_delivery_eval,
            selected_weights,
            provenance: RecoveryMeasurementProvenance::RealTeacherStudentKl,
            is_synthetic: false,
            tokens_processed,
        })
    }

    /// Explicit `SyntheticDemo` linear-MSE demo path (`is_synthetic: true`; NEVER real KL or real teacher measurement).
    /// Prefer [`Self::run_real_recovery_and_reload`] for genuine teacher-student KL recovery.
    #[allow(clippy::too_many_arguments)]
    pub fn run_synthetic_demo_and_reload(
        &self,
        r0_weights: &BTreeMap<ParamId, Vec<f32>>,
        roles: &BTreeMap<ParamId, RecoveryTensorRole>,
        teacher_weights: &BTreeMap<ParamId, Vec<f32>>,
        dev_inputs: &[Vec<f32>],
        protected_inputs: &[Vec<f32>],
        gradient_sign_override: f32,
    ) -> CoreResult<RecoveryRunOutcome> {
        self.run_recovery_and_reload(
            r0_weights,
            roles,
            teacher_weights,
            dev_inputs,
            protected_inputs,
            gradient_sign_override,
        )
    }

    /// Legacy `SyntheticDemo` linear-MSE recovery helper (`is_synthetic: true`, `provenance: SyntheticDemo`).
    /// Tagged explicitly as synthetic so callers can never mistake linear MSE for real KL distillation (`TV-07`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_recovery_and_reload(
        &self,
        r0_weights: &BTreeMap<ParamId, Vec<f32>>,
        roles: &BTreeMap<ParamId, RecoveryTensorRole>,
        teacher_weights: &BTreeMap<ParamId, Vec<f32>>,
        dev_inputs: &[Vec<f32>],
        protected_inputs: &[Vec<f32>],
        gradient_sign_override: f32,
    ) -> CoreResult<RecoveryRunOutcome> {
        if dev_inputs.is_empty() || protected_inputs.is_empty() {
            return Err(CoreError::Config(
                "RecoveryTrainer requires non-empty dev and protected inputs",
            ));
        }
        for pid in r0_weights.keys() {
            if !roles.contains_key(pid) || !teacher_weights.contains_key(pid) {
                return Err(CoreError::InvalidLayout(
                    "RecoveryTrainer role/teacher map missing ParamId",
                ));
            }
        }
        if self.stage == RecoveryStage::R1ShortScreening
            && (self.whitelist.allow_lora_adapter
                || self.whitelist.allow_bridge
                || self.whitelist.allow_mtp_head)
        {
            return Err(CoreError::Config(
                "R1ShortScreening whitelist permits only down_proj and/or router_correction",
            ));
        }

        // Snapshot frozen tensors (anything NOT allowed by whitelist) for byte-exact enforcement!
        let frozen_snapshots: BTreeMap<ParamId, Vec<u32>> = r0_weights
            .iter()
            .filter(|(pid, _)| !self.whitelist.allows(roles[pid]))
            .map(|(&pid, w)| (pid, w.iter().map(|v| v.to_bits()).collect()))
            .collect();

        let eval_synthetic_mse =
            |w: &BTreeMap<ParamId, Vec<f32>>, inputs: &[Vec<f32>]| -> CoreResult<f64> {
                let mut sum = 0.0_f64;
                for x in inputs {
                    let y_s = eval_synthetic_demo_linear_sum(w, x)?;
                    let y_t = eval_synthetic_demo_linear_sum(teacher_weights, x)?;
                    let d = y_s - y_t;
                    sum += d * d;
                }
                Ok(sum / (inputs.len() as f64))
            };

        // 1. Evaluate R0 in RELOADED delivery format (tagged SyntheticDemo!)
        let r0_repacked = repack_and_reload_delivery(r0_weights, self.delivery_format)?;
        let r0_delivery_eval = RecoveryEvalReceipt {
            stage: RecoveryStage::R0Unrecovered,
            is_reloaded_delivery_eval: true,
            delivery_format: self.delivery_format,
            delivery_content_tag: r0_repacked.content_tag,
            dev_kl_to_teacher: eval_synthetic_mse(&r0_repacked.reloaded_weights, dev_inputs)?,
            protected_domain_loss: eval_synthetic_mse(
                &r0_repacked.reloaded_weights,
                protected_inputs,
            )?,
            provenance: RecoveryMeasurementProvenance::SyntheticDemo,
            is_synthetic: true,
        };
        let teacher_self_loss = eval_synthetic_mse(teacher_weights, dev_inputs)?;

        // 2. Run whitelisted synthetic demo steps with early stopping & frozen byte-identity checks!
        let mut working = r0_weights.clone();
        let mut best_dev = eval_synthetic_mse(&working, dev_inputs)?;
        let mut best_weights = working.clone();
        let mut stale_steps = 0_usize;
        let mut steps_executed = 0_usize;
        let mut early_stop_reason = None;

        if self.stage != RecoveryStage::R0Unrecovered {
            for _step in 0..self.max_steps {
                steps_executed += 1;
                let mut grads: BTreeMap<ParamId, Vec<f32>> = BTreeMap::new();
                for (&pid, w) in &working {
                    if !self.whitelist.allows(roles[&pid]) {
                        continue;
                    }
                    let mut g = vec![0.0_f32; w.len()];
                    let inv_n = 2.0_f32 / (dev_inputs.len() as f32);
                    for x in dev_inputs {
                        let diff = (eval_synthetic_demo_linear_sum(&working, x)?
                            - eval_synthetic_demo_linear_sum(teacher_weights, x)?)
                            as f32;
                        for (i, slot) in g.iter_mut().enumerate() {
                            let xi = x[i % x.len()];
                            *slot += inv_n * diff * xi * gradient_sign_override;
                        }
                    }
                    grads.insert(pid, g);
                }
                for (pid, g) in grads {
                    let w = working
                        .get_mut(&pid)
                        .ok_or(CoreError::InvalidLayout("missing w"))?;
                    for (wi, &gi) in w.iter_mut().zip(&g) {
                        *wi -= self.lr * gi;
                    }
                }
                for (&pid, expected_bits) in &frozen_snapshots {
                    let cur_bits: Vec<u32> = working[&pid].iter().map(|v| v.to_bits()).collect();
                    if cur_bits != *expected_bits {
                        return Err(CoreError::NumericalFault(
                            "whitelist violation: frozen tensor mutated during recovery",
                        ));
                    }
                }

                let cur_dev = eval_synthetic_mse(&working, dev_inputs)?;
                let cur_prot = eval_synthetic_mse(&working, protected_inputs)?;
                if cur_prot > self.max_protected_loss {
                    early_stop_reason = Some("protected_domain_violation");
                    break;
                }
                if cur_dev + 1e-9 < best_dev {
                    best_dev = cur_dev;
                    best_weights = working.clone();
                    stale_steps = 0;
                } else {
                    stale_steps += 1;
                    if stale_steps >= self.early_stop_patience {
                        early_stop_reason = Some("dev_patience_exhausted");
                        break;
                    }
                }
            }
        }

        let candidate_float_eval = RecoveryEvalReceipt {
            stage: self.stage,
            is_reloaded_delivery_eval: false,
            delivery_format: DeliveryQuantFormat::Fp32Reference,
            delivery_content_tag: 0,
            dev_kl_to_teacher: eval_synthetic_mse(&best_weights, dev_inputs)?,
            protected_domain_loss: eval_synthetic_mse(&best_weights, protected_inputs)?,
            provenance: RecoveryMeasurementProvenance::SyntheticDemo,
            is_synthetic: true,
        };

        let cand_repacked = repack_and_reload_delivery(&best_weights, self.delivery_format)?;
        let candidate_delivery_eval = RecoveryEvalReceipt {
            stage: self.stage,
            is_reloaded_delivery_eval: true,
            delivery_format: self.delivery_format,
            delivery_content_tag: cand_repacked.content_tag,
            dev_kl_to_teacher: eval_synthetic_mse(&cand_repacked.reloaded_weights, dev_inputs)?,
            protected_domain_loss: eval_synthetic_mse(
                &cand_repacked.reloaded_weights,
                protected_inputs,
            )?,
            provenance: RecoveryMeasurementProvenance::SyntheticDemo,
            is_synthetic: true,
        };

        let (selected_stage, fell_back_to_r0) = select_recovery_candidate_on_delivery(
            &r0_delivery_eval,
            &candidate_delivery_eval,
            self.max_protected_loss,
            1e-6,
        )?;
        let selected_weights = if fell_back_to_r0 {
            r0_repacked.reloaded_weights
        } else {
            cand_repacked.reloaded_weights
        };

        Ok(RecoveryRunOutcome {
            requested_stage: self.stage,
            selected_stage,
            fell_back_to_r0,
            steps_executed,
            early_stop_reason,
            teacher_self_loss,
            r0_delivery_eval,
            candidate_float_eval,
            candidate_delivery_eval,
            selected_weights,
            provenance: RecoveryMeasurementProvenance::SyntheticDemo,
            is_synthetic: true,
            tokens_processed: 0,
        })
    }
}

fn log_softmax_f64(logits: &[f32], temp: f32) -> CoreResult<Vec<f64>> {
    if logits.is_empty() {
        return Err(CoreError::InvalidLayout(
            "log_softmax requires non-empty logits",
        ));
    }
    if !temp.is_finite() || temp <= 0.0 {
        return Err(CoreError::Config(
            "softmax temperature must be finite and positive",
        ));
    }
    let inv_t = 1.0_f64 / f64::from(temp);
    let mut scaled = Vec::with_capacity(logits.len());
    let mut max_v = f64::NEG_INFINITY;
    for &z in logits {
        if !z.is_finite() {
            return Err(CoreError::NumericalFault("non-finite logit in log_softmax"));
        }
        let s = f64::from(z) * inv_t;
        max_v = max_v.max(s);
        scaled.push(s);
    }
    let sum_exp: f64 = scaled.iter().map(|&s| (s - max_v).exp()).sum();
    let log_sum_shifted = sum_exp.ln();
    Ok(scaled
        .into_iter()
        .map(|s| (s - max_v) - log_sum_shifted)
        .collect())
}

fn validate_recovery_example(
    ex: &RealRecoveryExample,
    vocab_size: usize,
    input_dim: usize,
) -> CoreResult<()> {
    if ex.example_id.trim().is_empty() {
        return Err(CoreError::Config(
            "RealRecoveryExample example_id cannot be empty",
        ));
    }
    if ex.token_count == 0 {
        return Err(CoreError::Config(
            "RealRecoveryExample token_count must be > 0",
        ));
    }
    if ex.input.len() != input_dim || ex.input.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::InvalidLayout(
            "RealRecoveryExample input shape or finiteness invalid",
        ));
    }
    if let Some(logits) = &ex.teacher_logits {
        if logits.len() != vocab_size || logits.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidLayout(
                "RealRecoveryExample teacher_logits shape or finiteness invalid",
            ));
        }
    }
    Ok(())
}

fn resolve_teacher_logits(
    ex: &RealRecoveryExample,
    teacher_weights: Option<&BTreeMap<ParamId, Vec<f32>>>,
    vocab_size: usize,
    input_dim: usize,
) -> CoreResult<Vec<f32>> {
    if let Some(logits) = &ex.teacher_logits {
        if logits.len() != vocab_size {
            return Err(CoreError::InvalidLayout(
                "teacher_logits length != vocab_size",
            ));
        }
        return Ok(logits.clone());
    }
    let tw = teacher_weights.ok_or(CoreError::Config(
        "real recovery requires either teacher_weights or per-example teacher_logits",
    ))?;
    eval_logit_projection(tw, &ex.input, vocab_size, input_dim)
}

fn select_train_batch_within_budget(
    train_examples: &[RealRecoveryExample],
    remaining_budget: u64,
) -> Vec<RealRecoveryExample> {
    let mut batch = Vec::new();
    let mut used = 0_u64;
    for ex in train_examples {
        if used.saturating_add(ex.token_count) <= remaining_budget {
            used = used.saturating_add(ex.token_count);
            batch.push(ex.clone());
        }
    }
    batch
}

fn f32_vec_fingerprint(vals: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &v in vals {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn eval_synthetic_demo_linear_sum(
    weights: &BTreeMap<ParamId, Vec<f32>>,
    x: &[f32],
) -> CoreResult<f64> {
    if x.is_empty() {
        return Err(CoreError::InvalidLayout("empty input vector"));
    }
    let mut acc = 0.0_f64;
    for w in weights.values() {
        for (i, &wi) in w.iter().enumerate() {
            acc += f64::from(wi) * f64::from(x[i % x.len()]);
        }
    }
    Ok(acc)
}

#[cfg(test)]
#[path = "recovery_loop_tests.rs"]
mod tests;
