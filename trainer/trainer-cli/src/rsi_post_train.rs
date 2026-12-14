//! Post-Training v2.1 numerical primitives, exact Reverse KL, Real DPO (PT-10), Synchronous GRPO
//! (PT-11), Multi-Layer Reversible LoRA (PT-04, R11), and Inkling/MoE math kernels (N01-N20).

use std::collections::BTreeMap;
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::ParamId;
use tensvode_engine_sdk::{compute_model_identity_receipt, load_local_model_engine};
use tensvode_finetune_preference::dpo_loss_and_grads;
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_model_core::HybridSecurityModel;
use tensvode_optimizer_adamw::{AdamWConfig, AdamWOptimizer};
use tensvode_optimizer_core::ShardedParamGrad;

use crate::rsi_json::{RsiJson, parse_json};
use crate::rsi_sft::{MaskedSftSample, compute_backbone_hiddens, l2_diff, weights_sha256_hex};

/// Exact numerically stable masked cross-entropy loss and logit gradients (`N01`, `N17`).
/// Never applies an artificial `1e-12` probability floor; masked (`None`) positions get 0 gradient.
pub fn masked_ce_loss_and_grad_f64(
    logits_flat: &[f64],
    targets: &[Option<usize>],
    vocab_size: usize,
) -> CoreResult<(f64, Vec<f64>)> {
    if vocab_size == 0 || logits_flat.len() != targets.len().saturating_mul(vocab_size) {
        return Err(CoreError::InvalidLayout(
            "logits_flat length mismatch with targets * vocab_size",
        ));
    }
    let valid_count = targets.iter().filter(|t| t.is_some()).count();
    if valid_count == 0 {
        return Err(CoreError::Config("zero valid supervised positions"));
    }
    let inv_d = 1.0_f64 / (valid_count as f64);
    let mut total_nll = 0.0_f64;
    let mut grads = vec![0.0_f64; logits_flat.len()];

    for (pos, tgt_opt) in targets.iter().enumerate() {
        let Some(tgt) = *tgt_opt else {
            continue;
        };
        if tgt >= vocab_size {
            return Err(CoreError::InvalidLayout("target index >= vocab_size"));
        }
        let row = &logits_flat[pos * vocab_size..(pos + 1) * vocab_size];
        let g_row = &mut grads[pos * vocab_size..(pos + 1) * vocab_size];
        let max_l = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum_exp = 0.0_f64;
        for (g, &z) in g_row.iter_mut().zip(row.iter()) {
            let e = (z - max_l).exp();
            *g = e;
            sum_exp += e;
        }
        let log_z = max_l + sum_exp.ln();
        total_nll += log_z - row[tgt];

        let inv_sum = 1.0_f64 / sum_exp;
        for (v, g) in g_row.iter_mut().enumerate() {
            let mut p = *g * inv_sum;
            if v == tgt {
                p -= 1.0;
            }
            *g = p * inv_d;
        }
    }
    Ok((total_nll * inv_d, grads))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KlMode {
    /// Exact full-vocab Reverse KL `KL(P || Q) = sum_v P_v (log P_v - log Q_v)` (Spec §5.2).
    ExactReverse,
    /// Diagnostic-only k3 estimator `expm1(log Q(a) - log P(a)) - (log Q(a) - log P(a))` (N11/N15).
    K3Diagnostic,
    /// Diagnostic-only top-k + merged tail bucket KL (N16; NEVER exact full-vocab KL).
    BucketedDiagnostic,
    Off,
}

/// Computes exact KL(p || q) and exact derivative wrt policy logits `z_p` when `p = softmax(z_p)`.
/// Formula (Spec §5.2): `d KL(P || Q) / d z_v = P_v * (log P_v - log Q_v - KL(P || Q))`.
pub fn exact_kl_and_policy_logit_grad(p: &[f64], q: &[f64]) -> CoreResult<(f64, Vec<f64>)> {
    if p.len() != q.len() || p.is_empty() {
        return Err(CoreError::InvalidLayout(
            "exact_kl requires equal non-empty probability vectors",
        ));
    }
    let mut kl = 0.0_f64;
    for (&pv, &qv) in p.iter().zip(q.iter()) {
        if pv > 0.0 {
            if qv <= 0.0 {
                return Err(CoreError::NumericalFault(
                    "zero support in reference distribution Q where P > 0",
                ));
            }
            kl += pv * (pv.ln() - qv.ln());
        }
    }
    let mut grad = Vec::with_capacity(p.len());
    for (&pv, &qv) in p.iter().zip(q.iter()) {
        if pv > 0.0 {
            grad.push(pv * ((pv.ln() - qv.ln()) - kl));
        } else {
            grad.push(0.0);
        }
    }
    Ok((kl, grad))
}

/// Diagnostic-only single-action k3 value `expm1(delta) - delta` where `delta = log(q_a) - log(p_a)`.
pub fn k3_diagnostic_single(p_a: f64, q_a: f64) -> CoreResult<f64> {
    if p_a <= 0.0 || q_a <= 0.0 {
        return Err(CoreError::NumericalFault(
            "k3_diagnostic requires positive probabilities",
        ));
    }
    let delta = q_a.ln() - p_a.ln();
    Ok(delta.exp_m1() - delta)
}

/// Diagnostic-only top-k + merged tail bucket KL (N16 — explicitly distinct from exact KL).
pub fn bucketed_diagnostic_kl(p: &[f64], q: &[f64], keep_top_k: usize) -> CoreResult<f64> {
    if p.len() != q.len() || keep_top_k == 0 || keep_top_k > p.len() {
        return Err(CoreError::InvalidLayout(
            "invalid bucketed_diagnostic_kl args",
        ));
    }
    let mut kl = 0.0_f64;
    for i in 0..keep_top_k {
        if p[i] > 0.0 {
            kl += p[i] * (p[i].ln() - q[i].ln());
        }
    }
    let p_tail: f64 = p[keep_top_k..].iter().sum();
    let q_tail: f64 = q[keep_top_k..].iter().sum();
    if p_tail > 0.0 && q_tail > 0.0 {
        kl += p_tail * (p_tail.ln() - q_tail.ln());
    }
    Ok(kl)
}

/// Softcap `z = cap * tanh(u / cap)` and exact derivative `dz/du = 1 - (z/cap)^2` (`N13`).
#[must_use]
pub fn softcap_and_deriv(u: f64, cap: f64) -> (f64, f64) {
    let t = (u / cap).tanh();
    let z = cap * t;
    let deriv = 1.0 - t * t;
    (z, deriv)
}

/// L2 norm clipping `y = u * min(1, tau / ||u||)` and exact VJP `du` given upstream `dy` (`N13`).
#[must_use]
pub fn l2_clip_and_vjp(u: &[f64], tau: f64, dy: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let norm_sq: f64 = u.iter().map(|&x| x * x).sum();
    let norm = norm_sq.sqrt();
    if norm <= tau || norm == 0.0 {
        return (u.to_vec(), dy.to_vec());
    }
    let scale = tau / norm;
    let y: Vec<f64> = u.iter().map(|&x| x * scale).collect();
    let dot_u_dy: f64 = u.iter().zip(dy.iter()).map(|(&a, &b)| a * b).sum();
    let du: Vec<f64> = u
        .iter()
        .zip(dy.iter())
        .map(|(&ui, &dyi)| scale * (dyi - (dot_u_dy / norm_sq) * ui))
        .collect();
    (y, du)
}

/// Inkling-2-Mini Sigmoid Top-K MoE router (`N12`): selects top-K by `sigmoid(z) + bias`,
/// then normalizes ONLY unbiased `sigmoid(z)` and multiplies by `route_scale`.
pub fn sigmoid_topk_moe_route(
    logits: &[f64],
    bias: &[f64],
    top_k: usize,
    route_scale: f64,
) -> CoreResult<Vec<(usize, f64)>> {
    if logits.len() != bias.len() || top_k == 0 || top_k > logits.len() {
        return Err(CoreError::InvalidLayout(
            "invalid sigmoid_topk_moe_route args",
        ));
    }
    let sigs: Vec<f64> = logits.iter().map(|&z| 1.0 / (1.0 + (-z).exp())).collect();
    let mut order: Vec<(usize, f64)> = sigs
        .iter()
        .zip(bias.iter())
        .enumerate()
        .map(|(i, (&s, &b))| (i, s + b))
        .collect();
    // Deterministic tie-break: descending score, ascending expert index.
    order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut chosen: Vec<usize> = order.into_iter().take(top_k).map(|(i, _)| i).collect();
    chosen.sort_unstable();
    let denom: f64 = chosen.iter().map(|&i| sigs[i]).sum();
    if denom <= 0.0 {
        return Err(CoreError::NumericalFault("zero MoE router denominator"));
    }
    Ok(chosen
        .into_iter()
        .map(|i| (i, route_scale * sigs[i] / denom))
        .collect())
}

/// Explicit LoRA magnitude mode (`N19`, `R17`) preventing silent semantic conflation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterMagnitudeMode {
    PlainLora,
    LegacyOutputMultiplier,
    DoRaColumnNormalized,
}

/// Evaluates `x @ W_eff` for a 1-column / multi-column linear projection under explicit mode (`N19`).
pub fn apply_adapter_mode_1col(
    x: &[f64],
    w_col: &[f64],
    delta_col: &[f64],
    magnitude: f64,
    mode: AdapterMagnitudeMode,
) -> CoreResult<f64> {
    if x.len() != w_col.len() || x.len() != delta_col.len() {
        return Err(CoreError::InvalidLayout(
            "adapter mode vector length mismatch",
        ));
    }
    let w_plus: Vec<f64> = w_col
        .iter()
        .zip(delta_col.iter())
        .map(|(&w, &d)| w + d)
        .collect();
    let dot: f64 = x.iter().zip(w_plus.iter()).map(|(&xi, &wi)| xi * wi).sum();
    match mode {
        AdapterMagnitudeMode::PlainLora => Ok(dot),
        AdapterMagnitudeMode::LegacyOutputMultiplier => Ok(magnitude * dot),
        AdapterMagnitudeMode::DoRaColumnNormalized => {
            let col_norm = w_plus.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if col_norm <= 0.0 {
                return Err(CoreError::NumericalFault("zero column norm in DoRA"));
            }
            Ok((magnitude / col_norm) * dot)
        }
    }
}

/// GRPO group advantage normalization (`N04`, `N05`).
/// Returns `Ok(None)` when `population_std <= 1e-8` (zero-variance group MUST skip update!).
pub fn compute_grpo_group_advantages(rewards: &[f64], eps: f64) -> CoreResult<Option<Vec<f64>>> {
    if rewards.len() < 2 {
        return Err(CoreError::Config("GRPO group requires G >= 2 members"));
    }
    if rewards.iter().any(|r| !r.is_finite()) {
        return Err(CoreError::NumericalFault("non-finite reward in GRPO group"));
    }
    let n = rewards.len() as f64;
    let mean = rewards.iter().sum::<f64>() / n;
    let var = rewards
        .iter()
        .map(|&r| {
            let d = r - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let std = var.sqrt();
    if std <= 1e-8 {
        return Ok(None);
    }
    let adv = rewards.iter().map(|&r| (r - mean) / (std + eps)).collect();
    Ok(Some(adv))
}

/// Double-sided clipped GRPO/PPO surrogate objective `U` and exact derivative `dU / d(rho)` (`N06`).
#[must_use]
pub fn clipped_surrogate_and_grad(rho: f64, advantage: f64, delta: f64) -> (f64, f64) {
    let unclipped = rho * advantage;
    let lo = 1.0 - delta;
    let hi = 1.0 + delta;
    let clipped_rho = rho.clamp(lo, hi);
    let clipped = clipped_rho * advantage;
    if unclipped <= clipped {
        (unclipped, advantage)
    } else {
        let grad = if rho > lo && rho < hi { advantage } else { 0.0 };
        (clipped, grad)
    }
}

/// Generalized Advantage Estimation (`N07`) with separate `bootstrap_mask` and `continue_mask`.
pub fn compute_gae(
    rewards: &[f64],
    values: &[f64],
    next_value: f64,
    gamma: f64,
    lambda: f64,
    bootstrap_mask: f64,
    continue_mask: f64,
) -> CoreResult<(Vec<f64>, Vec<f64>)> {
    if rewards.len() != values.len() || rewards.is_empty() {
        return Err(CoreError::InvalidLayout(
            "GAE requires non-empty rewards and values of equal length",
        ));
    }
    let t_len = rewards.len();
    let mut advantages = vec![0.0_f64; t_len];
    let mut gae = 0.0_f64;
    for t in (0..t_len).rev() {
        let (v_next, b_mask, c_mask) = if t + 1 < t_len {
            (values[t + 1], 1.0, 1.0)
        } else {
            (next_value, bootstrap_mask, continue_mask)
        };
        let delta = rewards[t] + gamma * b_mask * v_next - values[t];
        gae = delta + gamma * lambda * c_mask * gae;
        advantages[t] = gae;
    }
    let returns: Vec<f64> = advantages
        .iter()
        .zip(values.iter())
        .map(|(&a, &v)| a + v)
        .collect();
    Ok((advantages, returns))
}

#[derive(Clone, Debug)]
pub struct RealDpoConfig {
    pub beta: f64,
    pub steps: usize,
    pub lr: f64,
    pub max_seq_len: usize,
    pub seed: u64,
    pub run_id: String,
}

#[derive(Clone, Debug)]
pub struct RealDpoReport {
    pub model_id: String,
    pub base_sha256: String,
    pub reference_sha256_before: String,
    pub reference_sha256_after: String,
    pub pairs_used: usize,
    pub steps_executed: usize,
    pub loss_init: f64,
    pub loss_final: f64,
    pub mean_margin_before: f64,
    pub mean_margin_after: f64,
    pub param_l2_delta: f64,
}

struct ScoredPairBatch {
    chosen_h: Vec<f32>,
    chosen_tgts: Vec<usize>,
    rejected_h: Vec<f32>,
    rejected_tgts: Vec<usize>,
    ref_chosen_logp: f64,
    ref_rejected_logp: f64,
}

/// Real DPO training (`PT-10`, `N02`, `R04`, `R15`):
/// - Strictly validates `--dataset <pairs.jsonl>` (rejects missing/empty/identical pairs).
/// - Scores policy & frozen reference across all 4 branches `(p+, p-, r+, r-)`.
/// - Computes exact analytical DPO gradients on `lm_head`, updates via AdamW, proves frozen
///   reference SHA-256 unchanged, initial loss == `ln(2)` when policy == ref, and fixed-batch
///   margin improvement after updates.
pub fn run_real_dpo_training(
    model_dir: &Path,
    dataset_path: &Path,
    cfg: &RealDpoConfig,
) -> CoreResult<RealDpoReport> {
    run_real_dpo_training_with_ckpt(model_dir, dataset_path, cfg, None, None)
}

/// Real DPO training with optional deterministic `TVCKPT17` checkpoint save/resume (`ParamId(200)`),
/// exportable directly via `tv-train export --strict --candidate <ckpt> --base-model <hf>` as `tv-head-v1`.
pub fn run_real_dpo_training_with_ckpt(
    model_dir: &Path,
    dataset_path: &Path,
    cfg: &RealDpoConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<RealDpoReport> {
    if !cfg.beta.is_finite() || cfg.beta <= 0.0 {
        return Err(CoreError::Config("DPO --beta must be finite and > 0"));
    }
    if cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err(CoreError::Config(
            "DPO --steps must be >= 1 and --lr must be finite and > 0",
        ));
    }
    let raw = std::fs::read_to_string(dataset_path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read DPO pair dataset {}: {e}",
            dataset_path.display()
        ))
    })?;
    let dataset_sha256 = tensvode_loader_manifest::sha2::hex_lower(
        &tensvode_loader_manifest::sha2::sha256(raw.as_bytes()),
    );
    let mut raw_pairs: Vec<(String, String, String)> = Vec::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let val = parse_json(t)?;
        let prompt = val
            .get("prompt")
            .and_then(RsiJson::as_str)
            .filter(|s| !s.is_empty())
            .ok_or(CoreError::Config("DPO record missing non-empty `prompt`"))?
            .to_string();
        let chosen = val
            .get("chosen")
            .and_then(RsiJson::as_str)
            .filter(|s| !s.is_empty())
            .ok_or(CoreError::Config("DPO record missing non-empty `chosen`"))?
            .to_string();
        let rejected = val
            .get("rejected")
            .and_then(RsiJson::as_str)
            .filter(|s| !s.is_empty())
            .ok_or(CoreError::Config("DPO record missing non-empty `rejected`"))?
            .to_string();
        if chosen == rejected {
            return Err(CoreError::Config(
                "DPO record has identical `chosen` and `rejected` responses",
            ));
        }
        raw_pairs.push((prompt, chosen, rejected));
    }
    if raw_pairs.is_empty() {
        return Err(CoreError::Config(
            "DPO dataset contains zero valid preference pairs",
        ));
    }

    let model_id = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("hf-model")
        .to_string();
    let receipt = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-dpo-train",
        None,
        Some(&cfg.run_id),
    )?;
    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    let hidden_dim = model.config.hidden_dim;
    let vocab_size = model.config.vocab_size;

    let tok_bytes = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;

    let ref_lm_head = model.heads.lm_head.weight.clone();
    let reference_sha256_before = weights_sha256_hex(&ref_lm_head);
    let mut policy_lm_head = ref_lm_head.clone();

    let mut pairs = Vec::with_capacity(raw_pairs.len());
    for (idx, (prompt, chosen, rejected)) in raw_pairs.iter().enumerate() {
        let p_toks: Vec<u32> = tokenizer
            .encode_bytes(prompt.as_bytes(), None)?
            .tokens
            .into_iter()
            .map(|t| t.0)
            .collect();
        let c_toks: Vec<u32> = tokenizer
            .encode_bytes(chosen.as_bytes(), None)?
            .tokens
            .into_iter()
            .map(|t| t.0)
            .collect();
        let r_toks: Vec<u32> = tokenizer
            .encode_bytes(rejected.as_bytes(), None)?
            .tokens
            .into_iter()
            .map(|t| t.0)
            .collect();
        if p_toks.is_empty() || c_toks.is_empty() || r_toks.is_empty() {
            return Err(CoreError::Config(
                "DPO pair tokenized to empty prompt/chosen/rejected",
            ));
        }

        let build_sample = |suffix: &[u32], tag: &str| -> MaskedSftSample {
            let mut full = Vec::with_capacity(p_toks.len() + suffix.len());
            full.extend_from_slice(&p_toks);
            full.extend_from_slice(suffix);
            if full.len() > cfg.max_seq_len {
                full.truncate(cfg.max_seq_len);
            }
            let input_ids = full[..full.len() - 1].to_vec();
            let mut target_ids = vec![None; input_ids.len()];
            let mut sup = 0_usize;
            for pos in (p_toks.len().saturating_sub(1))..input_ids.len() {
                target_ids[pos] = Some(full[pos + 1] as usize);
                sup += 1;
            }
            MaskedSftSample {
                sample_id: format!("dpo-{idx}-{tag}"),
                input_ids,
                target_ids,
                supervised_tokens: sup,
                truncated: false,
                truncated_tokens: 0,
            }
        };

        let c_sample = build_sample(&c_toks, "chosen");
        let r_sample = build_sample(&r_toks, "rejected");
        if c_sample.supervised_tokens == 0 || r_sample.supervised_tokens == 0 {
            continue;
        }
        let hiddens = compute_backbone_hiddens(model, &[c_sample.clone(), r_sample.clone()])?;
        let extract = |sample: &MaskedSftSample, h: &[f32]| -> (Vec<f32>, Vec<usize>) {
            let mut rows = Vec::new();
            let mut tgts = Vec::new();
            for (t, opt) in sample.target_ids.iter().enumerate() {
                if let Some(y) = *opt {
                    rows.extend_from_slice(&h[t * hidden_dim..(t + 1) * hidden_dim]);
                    tgts.push(y);
                }
            }
            (rows, tgts)
        };
        let (chosen_h, chosen_tgts) = extract(&c_sample, &hiddens[0]);
        let (rejected_h, rejected_tgts) = extract(&r_sample, &hiddens[1]);
        let (ref_chosen_logp, _) = seq_logp_and_grad(
            &chosen_h,
            &chosen_tgts,
            &ref_lm_head,
            hidden_dim,
            vocab_size,
            0.0,
        )?;
        let (ref_rejected_logp, _) = seq_logp_and_grad(
            &rejected_h,
            &rejected_tgts,
            &ref_lm_head,
            hidden_dim,
            vocab_size,
            0.0,
        )?;
        pairs.push(ScoredPairBatch {
            chosen_h,
            chosen_tgts,
            rejected_h,
            rejected_tgts,
            ref_chosen_logp,
            ref_rejected_logp,
        });
    }
    if pairs.is_empty() {
        return Err(CoreError::Config(
            "all DPO pairs had zero supervised completion tokens",
        ));
    }

    let eval_fixed_batch = |w: &[f32]| -> CoreResult<(f64, f64)> {
        let mut sum_loss = 0.0_f64;
        let mut sum_margin = 0.0_f64;
        for p in &pairs {
            let (pc, _) =
                seq_logp_and_grad(&p.chosen_h, &p.chosen_tgts, w, hidden_dim, vocab_size, 0.0)?;
            let (pr, _) = seq_logp_and_grad(
                &p.rejected_h,
                &p.rejected_tgts,
                w,
                hidden_dim,
                vocab_size,
                0.0,
            )?;
            let out = dpo_loss_and_grads(pc, pr, p.ref_chosen_logp, p.ref_rejected_logp, cfg.beta)?;
            sum_loss += out.loss;
            sum_margin += out.implicit_reward_margin;
        }
        let n = pairs.len() as f64;
        Ok((sum_loss / n, sum_margin / n))
    };

    let mut opt = AdamWOptimizer::new(AdamWConfig {
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });
    let mut global_step = 0_u64;
    if let Some(rp) = resume_ckpt {
        let loaded = crate::rsi_sft::VersionedResumeCheckpoint::load_verified(
            rp,
            Some(&receipt.base_sha256),
            Some(&dataset_sha256),
        )?;
        let Some(rw) = loaded.inner.master_weights.get(&ParamId(200)) else {
            return Err(CoreError::ArtifactCorrupted(
                "DPO resume checkpoint missing ParamId(200) policy_lm_head",
            ));
        };
        if rw.len() != policy_lm_head.len() {
            return Err(CoreError::ArtifactVerify(
                "DPO resume checkpoint weight shape mismatch",
            ));
        }
        policy_lm_head.clone_from(rw);
        global_step = loaded.inner.global_step;
        opt.step_t = loaded.inner.optimizer.step_count;
        if let Some(mom) = loaded.inner.optimizer.moments.get(&ParamId(200)) {
            opt.states.insert(
                ParamId(200),
                tensvode_optimizer_adamw::AdamWMoments {
                    m: mom.exp_avg.clone(),
                    v: mom.exp_avg_sq.clone(),
                },
            );
        }
    }

    let (loss_init, mean_margin_before) = eval_fixed_batch(&policy_lm_head)?;

    let inv_pairs = 1.0_f64 / (pairs.len() as f64);
    let mut steps_executed = 0_usize;
    while (global_step as usize) < cfg.steps {
        let mut total_grad = vec![0.0_f32; hidden_dim * vocab_size];
        for p in &pairs {
            let (pc, _) = seq_logp_and_grad(
                &p.chosen_h,
                &p.chosen_tgts,
                &policy_lm_head,
                hidden_dim,
                vocab_size,
                0.0,
            )?;
            let (pr, _) = seq_logp_and_grad(
                &p.rejected_h,
                &p.rejected_tgts,
                &policy_lm_head,
                hidden_dim,
                vocab_size,
                0.0,
            )?;
            let out = dpo_loss_and_grads(pc, pr, p.ref_chosen_logp, p.ref_rejected_logp, cfg.beta)?;
            let (_, gc) = seq_logp_and_grad(
                &p.chosen_h,
                &p.chosen_tgts,
                &policy_lm_head,
                hidden_dim,
                vocab_size,
                out.d_policy_chosen_logp * inv_pairs,
            )?;
            let (_, gr) = seq_logp_and_grad(
                &p.rejected_h,
                &p.rejected_tgts,
                &policy_lm_head,
                hidden_dim,
                vocab_size,
                out.d_policy_rejected_logp * inv_pairs,
            )?;
            for ((dst, &a), &b) in total_grad.iter_mut().zip(gc.iter()).zip(gr.iter()) {
                *dst += a + b;
            }
        }
        if total_grad.iter().any(|g| !g.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite gradient in real DPO step",
            ));
        }
        let mut pg = [ShardedParamGrad {
            param_id: ParamId(200),
            shard_groups: 0,
            weight_decay: false,
            master_weights: std::mem::take(&mut policy_lm_head),
            grads: total_grad,
        }];
        opt.step(&mut pg, cfg.lr)?;
        policy_lm_head = std::mem::take(&mut pg[0].master_weights);
        global_step += 1;
        steps_executed += 1;
    }

    let (loss_final, mean_margin_after) = eval_fixed_batch(&policy_lm_head)?;
    let reference_sha256_after = weights_sha256_hex(&ref_lm_head);
    let param_l2_delta = l2_diff(&ref_lm_head, &policy_lm_head);

    if let Some(sp) = save_ckpt {
        let mut weights_map = BTreeMap::new();
        weights_map.insert(ParamId(200), policy_lm_head);
        let mut moments = BTreeMap::new();
        if let Some(m) = opt.states.get(&ParamId(200)) {
            moments.insert(
                ParamId(200),
                tensvode_optimizer_state::ParamMomentState {
                    exp_avg: m.m.clone(),
                    exp_avg_sq: m.v.clone(),
                },
            );
        }
        let rng = tensvode_trainer_rng::TrainerRngSuite::new(cfg.seed, global_step as usize);
        let ckpt = crate::rsi_sft::VersionedResumeCheckpoint {
            schema_version: 2,
            artifact_kind: crate::rsi_sft::TV_CKPT_KIND_RESUME.to_string(),
            model_sha256: receipt.base_sha256.clone(),
            dataset_sha256,
            seed: cfg.seed,
            run_id: cfg.run_id.clone(),
            inner: tensvode_trainer_checkpoint::TrainingCheckpoint {
                global_step,
                epoch: 0,
                sampler_cursor: 0,
                loss_scaler_scale: 1.0,
                loss_scaler_consecutive_finite: global_step,
                rng_states: tensvode_trainer_checkpoint::TrainingCheckpoint::capture_rng(&rng),
                master_weights: weights_map,
                optimizer: tensvode_optimizer_state::OptimizerStateSnapshot {
                    step_count: opt.step_t,
                    moments,
                },
            },
        };
        ckpt.save_atomic(sp)?;
    }

    Ok(RealDpoReport {
        model_id,
        base_sha256: receipt.base_sha256,
        reference_sha256_before,
        reference_sha256_after,
        pairs_used: pairs.len(),
        steps_executed,
        loss_init,
        loss_final,
        mean_margin_before,
        mean_margin_after,
        param_l2_delta,
    })
}

fn seq_logp_and_grad(
    h_rows: &[f32],
    tgts: &[usize],
    lm_w: &[f32],
    hidden_dim: usize,
    vocab_size: usize,
    upstream_d_logp: f64,
) -> CoreResult<(f64, Vec<f32>)> {
    let mut sum_logp = 0.0_f64;
    let mut grad_w = if upstream_d_logp == 0.0 {
        Vec::new()
    } else {
        vec![0.0_f32; hidden_dim * vocab_size]
    };
    let mut logits = vec![0.0_f64; vocab_size];

    for (p, &tgt) in tgts.iter().enumerate() {
        let h = &h_rows[p * hidden_dim..(p + 1) * hidden_dim];
        logits.fill(0.0);
        for (i, &hi) in h.iter().enumerate() {
            let hf = f64::from(hi);
            let w_row = &lm_w[i * vocab_size..(i + 1) * vocab_size];
            for (l, &wv) in logits.iter_mut().zip(w_row.iter()) {
                *l += hf * f64::from(wv);
            }
        }
        let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let z_tgt = logits[tgt];
        let mut sum_exp = 0.0_f64;
        for l in &mut logits {
            *l = (*l - max_l).exp();
            sum_exp += *l;
        }
        let log_z = max_l + sum_exp.ln();
        sum_logp += z_tgt - log_z;

        if upstream_d_logp != 0.0 {
            let inv_sum = 1.0 / sum_exp;
            for (v, l) in logits.iter_mut().enumerate() {
                // d(log p_tgt) / d(z_v) = one_hot(tgt) - softmax(z_v)
                let mut dl = -(*l * inv_sum);
                if v == tgt {
                    dl += 1.0;
                }
                *l = dl * upstream_d_logp;
            }
            for (i, &hi) in h.iter().enumerate() {
                let hf = f64::from(hi);
                let g_row = &mut grad_w[i * vocab_size..(i + 1) * vocab_size];
                for (g, &dl) in g_row.iter_mut().zip(logits.iter()) {
                    *g += (hf * dl) as f32;
                }
            }
        }
    }
    Ok((sum_logp, grad_w))
}

/// Deterministic lexicographic `ParamId` registry (`Spec §4.1`, `PT-04`).
/// Guarantees `ParamId` assignment is independent of insertion/save order.
#[derive(Clone, Debug)]
pub struct DeterministicParamRegistry {
    pub key_to_id: BTreeMap<String, ParamId>,
    pub registry_sha256: String,
}

impl DeterministicParamRegistry {
    #[must_use]
    pub fn from_canonical_keys(keys: &[String]) -> Self {
        let mut sorted: Vec<String> = keys.to_vec();
        sorted.sort();
        sorted.dedup();
        let mut key_to_id = BTreeMap::new();
        let mut hash_buf = Vec::new();
        for (idx, key) in sorted.into_iter().enumerate() {
            let pid = ParamId((idx + 1) as u32);
            hash_buf.extend_from_slice(key.as_bytes());
            hash_buf.push(b'\n');
            key_to_id.insert(key, pid);
        }
        let registry_sha256 = tensvode_loader_manifest::sha2::hex_lower(
            &tensvode_loader_manifest::sha2::sha256(&hash_buf),
        );
        Self {
            key_to_id,
            registry_sha256,
        }
    }
}

#[derive(Clone, Debug)]
struct ActiveBypassAdapter {
    _id: String,
    lora_a: Vec<f32>,
    lora_b: Vec<f32>,
    rank: usize,
    scaling: f32,
}

/// Read-only bypass adapter slot (`R11`): proves `Base -> A -> B -> Unload` across N rounds
/// leaves frozen base weights bit-identical (`base_sha256` invariant!).
#[derive(Clone, Debug)]
pub struct ReadOnlyBypassLinear {
    pub in_features: usize,
    pub out_features: usize,
    base_weight: Vec<f32>,
    base_sha256: String,
    active_adapter: Option<ActiveBypassAdapter>,
}

impl ReadOnlyBypassLinear {
    #[must_use]
    pub fn new(in_features: usize, out_features: usize, base_weight: Vec<f32>) -> Self {
        let base_sha256 = weights_sha256_hex(&base_weight);
        Self {
            in_features,
            out_features,
            base_weight,
            base_sha256,
            active_adapter: None,
        }
    }

    pub fn attach_adapter(
        &mut self,
        id: String,
        lora_a: Vec<f32>,
        lora_b: Vec<f32>,
        rank: usize,
        scaling: f32,
    ) -> CoreResult<()> {
        if rank == 0
            || lora_a.len() != self.in_features * rank
            || lora_b.len() != rank * self.out_features
        {
            return Err(CoreError::InvalidLayout(
                "LoRA bypass adapter dimensions mismatch",
            ));
        }
        self.active_adapter = Some(ActiveBypassAdapter {
            _id: id,
            lora_a,
            lora_b,
            rank,
            scaling,
        });
        Ok(())
    }

    pub fn detach_adapter(&mut self) {
        self.active_adapter = None;
    }

    #[must_use]
    pub fn base_sha256(&self) -> &str {
        &self.base_sha256
    }

    #[must_use]
    pub fn verify_base_immutable(&self) -> bool {
        weights_sha256_hex(&self.base_weight) == self.base_sha256
    }

    #[must_use]
    pub fn forward_row(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0_f32; self.out_features];
        for (i, &xi) in x.iter().enumerate() {
            let row = &self.base_weight[i * self.out_features..(i + 1) * self.out_features];
            for (dst, &w) in y.iter_mut().zip(row.iter()) {
                *dst += xi * w;
            }
        }
        if let Some(ref adp) = self.active_adapter {
            let mut low = vec![0.0_f32; adp.rank];
            for (i, &xi) in x.iter().enumerate() {
                let a_row = &adp.lora_a[i * adp.rank..(i + 1) * adp.rank];
                for k in 0..adp.rank {
                    low[k] += xi * a_row[k];
                }
            }
            for k in 0..adp.rank {
                let sl = adp.scaling * low[k];
                let b_row = &adp.lora_b[k * self.out_features..(k + 1) * self.out_features];
                for (dst, &bv) in y.iter_mut().zip(b_row.iter()) {
                    *dst += sl * bv;
                }
            }
        }
        y
    }
}

/// Multi-layer LoRA registration & read-only bypass helper for `HybridSecurityModel` (`PT-04`).
pub fn register_multilayer_lora_targets(
    model: &HybridSecurityModel,
) -> CoreResult<DeterministicParamRegistry> {
    if model.gqa_blocks.len() < 2 {
        return Err(CoreError::Config(
            "multi-layer LoRA requires a model with >= 2 GQA physical layers",
        ));
    }
    let mut keys = Vec::new();
    for idx in 0..model.gqa_blocks.len() {
        keys.push(format!("gqa_blocks.{idx}.o_proj.lora_a"));
        keys.push(format!("gqa_blocks.{idx}.o_proj.lora_b"));
        keys.push(format!("gqa_blocks.{idx}.down_proj.lora_a"));
        keys.push(format!("gqa_blocks.{idx}.down_proj.lora_b"));
    }
    Ok(DeterministicParamRegistry::from_canonical_keys(&keys))
}
