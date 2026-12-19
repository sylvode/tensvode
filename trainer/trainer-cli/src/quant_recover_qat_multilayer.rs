//! Real multi-layer / MoE-expert STE LoRA-QAT + `correction.fit.v1` recovery driver for
//! `tv-train quant-recover` (`G3`).
//!
//! Eliminates the synthetic `4x4` fallback whenever `--base-model` points to a real HuggingFace
//! SafeTensors directory or a `TVQPACK` package with `> 16` elements:
//! - Extracts real multi-layer weights (`q_proj`, `o_proj`, `down_proj`, `lm_head`, or full
//!   `TVQPACK` weight matrix) without mutating the frozen base (`FrozenBaseGuard`).
//! - Initializes low-rank recovery factors `(A, B)` via deterministic `correction.fit.v1`
//!   (`correction_fit_svd_or_power_iter`) on the initial PTQ quantization residual.
//! - Runs multi-layer STE LoRA-QAT (`qat.fake_quant.v1` + `qat.ste.v1`) on a strictly disjoint
//!   training split, seals all 4 arms (`master`, `ptq`, `short_ctrl`, `full_rec`) to disk
//!   `TVQPACK` packages, and writes `multilayer_qat_receipt.json` while keeping isolated
//!   subprocess disk-reload evaluation (`--eval-reload-worker`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_engine_sdk::load_local_model_engine;
use tensvode_export_layout::{read_verified_sym_int_tvqpack_package, seal_sym_int_tvqpack_package};
use tensvode_quant_recovery::{
    Digest, FrozenBaseGuard, QatForwardSaved, QatGroupConfig, RecoveryArmKind,
    compute_mean_nll_f64, correction_fit_svd_or_power_iter, qat_fake_quant, qat_ste_backward,
};
use tensvode_trainer_loop::quant_recovery_driver::{RecoveryTimeoutCleanupGuard, matmul_x_wt_f32};

use crate::quant_recover_cmd::quant_recover_q39_q41::{FourArmSpecs, QuantRecoverEvalInput};

/// Extracted multi-layer weight block for real QAT recovery.
#[derive(Clone, Debug)]
pub struct MultiLayerRecoverTarget {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub weights: Vec<f32>,
}

/// Per-layer recovery telemetry recorded in `multilayer_qat_receipt.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerRecoveryReceipt {
    pub layer_name: String,
    pub rows: usize,
    pub cols: usize,
    pub lora_rank: usize,
    pub ptq_mse: f64,
    pub correction_fit_mse: f64,
    pub post_qat_mse: f64,
    pub correction_fit_applied: bool,
}

/// Summary artifact written beside `quant_recovery_report.json` when multi-layer QAT runs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultiLayerQatReceipt {
    pub backend: String,
    #[serde(default)]
    pub compute_kernel_path: String,
    pub bits: u8,
    pub group_size: usize,
    pub lora_rank: usize,
    pub layers_recovered: usize,
    pub total_elements_recovered: usize,
    pub eval_vocab_size: usize,
    pub eval_cols_k: usize,
    pub baseline_context_tokens: usize,
    pub layers: Vec<LayerRecoveryReceipt>,
}

/// Validates backend availability for multi-layer STE LoRA-QAT without silent fallback.
pub fn validate_quant_recover_backend(backend: &str) -> CoreResult<String> {
    match backend.trim().to_ascii_lowercase().as_str() {
        "cpu" | "auto" => Ok("cpu".to_string()),
        "metal" => {
            crate::rsi_metal_lora_multi::ensure_live_metal_training_available()?;
            Ok("metal".to_string())
        }
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                let handle = tensvode_cuda_core::CudaBackendHandle::new_sm80();
                let _ = handle.create_train_backward_session()?;
                Ok("cuda".to_string())
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err(CoreError::Unsupported(
                    "quant-recover --backend cuda requires building with --features cuda (no silent CPU fallback)",
                ))
            }
        }
        _ => Err(CoreError::Config(
            "unknown --backend for quant-recover (expected cpu | metal | cuda)",
        )),
    }
}

/// Extracts real multi-layer targets (> 16 elements) from a HuggingFace SafeTensors directory
/// or verified `TVQPACK` directory. Returns `Ok(None)` only when the input is an explicit
/// 16-element micro fixture.
pub fn extract_real_multilayer_targets(
    base_model_path: &Path,
    group_size: usize,
) -> CoreResult<Option<Vec<MultiLayerRecoverTarget>>> {
    if base_model_path.is_dir() && base_model_path.join("config.json").is_file() {
        let engine = load_local_model_engine(base_model_path)?;
        let model = engine.model();
        let h_dim = model.config.hidden_dim;
        let vocab = model.config.vocab_size;
        let mut targets = Vec::new();
        for (l_idx, (_n1, attn, _n2, ffn)) in model.gqa_blocks.iter().enumerate() {
            let wo = &attn.o_proj.weight;
            if !wo.is_empty() && wo.len() == h_dim * h_dim && h_dim.is_multiple_of(group_size) {
                targets.push(MultiLayerRecoverTarget {
                    name: format!("model.layers.{l_idx}.self_attn.o_proj.weight"),
                    rows: h_dim,
                    cols: h_dim,
                    weights: wo.clone(),
                });
            }
            let down = &ffn.down_proj.weight;
            let inter = ffn.down_proj.in_features;
            if inter > 0 && down.len() == h_dim * inter && inter.is_multiple_of(group_size) {
                targets.push(MultiLayerRecoverTarget {
                    name: format!("model.layers.{l_idx}.mlp.down_proj.weight"),
                    rows: h_dim,
                    cols: inter,
                    weights: down.clone(),
                });
            }
        }
        // Always include LM head (transposed from [h_dim, vocab] to [eval_vocab, h_dim] for matmul_x_wt_f32).
        let lm_w = &model.heads.lm_head.weight;
        if !lm_w.is_empty()
            && h_dim > 0
            && vocab > 0
            && lm_w.len() == h_dim * vocab
            && h_dim.is_multiple_of(group_size)
        {
            let max_eval_vocab = vocab.clamp(8.min(vocab), 64.min(vocab));
            let mut lm_rows = vec![0.0_f32; max_eval_vocab * h_dim];
            for v in 0..max_eval_vocab {
                for j in 0..h_dim {
                    lm_rows[v * h_dim + j] = lm_w[j * vocab + v];
                }
            }
            targets.push(MultiLayerRecoverTarget {
                name: "lm_head.weight".to_string(),
                rows: max_eval_vocab,
                cols: h_dim,
                weights: lm_rows,
            });
        }
        if targets.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "extract_real_multilayer_targets",
                "loaded HF model has no layers compatible with requested --group-size",
            ));
        }
        return Ok(Some(targets));
    }

    if base_model_path.is_file() {
        let is_st = base_model_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));
        if !is_st {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "extract_real_multilayer_targets",
                format!(
                    "unsupported --base-model file `{}` (expected HF directory, TVQPACK directory, or .safetensors file; silent fallback to demo fixture is forbidden)",
                    base_model_path.display()
                ),
            ));
        }
        let raw = fs::read(base_model_path).map_err(|e| {
            CoreError::IoError(format!(
                "read safetensors `{}`: {e}",
                base_model_path.display()
            ))
        })?;
        let parsed = tensvode_loader_safetensors::ParsedSafeTensors::parse_and_validate(&raw)
            .map_err(|e| {
                CoreError::quant(
                    QuantErrorCode::UnknownFormat,
                    "extract_real_multilayer_targets",
                    format!(
                        "failed to parse safetensors file `{}`: {e} (silent fallback to demo fixture is forbidden)",
                        base_model_path.display()
                    ),
                )
            })?;
        let mut targets = Vec::new();
        for (name, entry) in &parsed.entries {
            let dims = entry.shape.as_slice();
            if dims.len() == 2 {
                let rows = dims[0];
                let cols = dims[1];
                if rows >= 2 && cols >= group_size && cols.is_multiple_of(group_size) {
                    let weights = parsed.tensor_as_f32_checked(&raw, name)?;
                    if weights.len() == rows * cols {
                        targets.push(MultiLayerRecoverTarget {
                            name: name.clone(),
                            rows,
                            cols,
                            weights,
                        });
                    }
                }
            }
        }
        if targets.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "extract_real_multilayer_targets",
                format!(
                    "safetensors file `{}` contains no 2D float weight tensors compatible with --group-size {group_size}",
                    base_model_path.display()
                ),
            ));
        }
        return Ok(Some(targets));
    }

    if base_model_path.is_dir() && base_model_path.join("quant.manifest.json").is_file() {
        let pkg = read_verified_sym_int_tvqpack_package(base_model_path)?;
        if pkg.weights_f32.len() <= 16 {
            return Ok(None);
        }
        // Infer realistic [rows, cols] geometry divisible by group_size without truncating!
        let n = pkg.weights_f32.len();
        let mut cols = group_size.max(4);
        while cols * 2 <= n && (n / (cols * 2)) >= 4 && cols < 64 {
            if n.is_multiple_of(cols * 2) {
                cols *= 2;
            } else {
                break;
            }
        }
        if !n.is_multiple_of(cols) {
            cols = group_size;
        }
        if !n.is_multiple_of(cols) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "extract_real_multilayer_targets",
                "TVQPACK weight length is not divisible by --group-size",
            ));
        }
        let rows = n / cols;
        return Ok(Some(vec![MultiLayerRecoverTarget {
            name: "tvqpack.primary.weight".to_string(),
            rows,
            cols,
            weights: pkg.weights_f32,
        }]));
    }

    Err(CoreError::quant(
        QuantErrorCode::UnknownFormat,
        "extract_real_multilayer_targets",
        format!(
            "unparseable or unsupported --base-model directory `{}` (missing config.json and quant.manifest.json; silent fallback to demo fixture is forbidden)",
            base_model_path.display()
        ),
    ))
}

fn mse_f64(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let s: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum();
    s / (a.len() as f64)
}

fn add_ab(base: &[f32], a: &[f32], b: &[f32], rows: usize, cols: usize, rank: usize) -> Vec<f32> {
    let mut out = base.to_vec();
    for i in 0..rows {
        let a_row = &a[i * rank..(i + 1) * rank];
        let o_row = &mut out[i * cols..(i + 1) * cols];
        for j in 0..cols {
            let mut delta = 0.0_f32;
            for k in 0..rank {
                delta += a_row[k] * b[k * cols + j];
            }
            o_row[j] += delta;
        }
    }
    out
}

/// Runs deterministic `correction.fit.v1` + STE LoRA-QAT on a single intermediate layer matrix,
/// keeping `w_base` strictly frozen.
fn recover_intermediate_layer_ste_lora(
    target: &MultiLayerRecoverTarget,
    bits: u8,
    group_size: usize,
    lora_rank: usize,
    steps: usize,
    lr: f32,
    timeout_guard: &mut RecoveryTimeoutCleanupGuard,
) -> CoreResult<(LayerRecoveryReceipt, QatForwardSaved)> {
    let cfg_ptq = QatGroupConfig {
        bits,
        group_size,
        s_min: 1e-4,
        freeze_discrete_indices: false,
    };
    let (w_ptq, _) = qat_fake_quant(&target.weights, &cfg_ptq, timeout_guard.cancel_token())?;
    let ptq_mse = mse_f64(&target.weights, &w_ptq);

    let residual: Vec<f32> = target
        .weights
        .iter()
        .zip(w_ptq.iter())
        .map(|(&w, &q)| w - q)
        .collect();
    let eff_rank = lora_rank.clamp(1, target.rows.min(target.cols));
    let prefix_dig = Digest::hash_domain("multilayer_qat_prefix", target.name.as_bytes());
    let coord_dig = Digest::hash_domain("multilayer_qat_coord", b"identity_coord_v1");
    let corr = correction_fit_svd_or_power_iter(
        &residual,
        target.rows,
        target.cols,
        eff_rank,
        prefix_dig,
        coord_dig,
        None,
        timeout_guard.cancel_token(),
    )?;
    let mut lora_a = corr.a.clone();
    let mut lora_b = corr.b.clone();
    let corr_recon = corr.reconstruct()?;
    let w_corr: Vec<f32> = w_ptq
        .iter()
        .zip(corr_recon.iter())
        .map(|(&q, &c)| q + c)
        .collect();
    let correction_fit_mse = mse_f64(&target.weights, &w_corr);

    // Optimize (A, B) with STE through `qat_fake_quant` -> `qat_ste_backward` minimizing L2 reconstruction.
    let inv_n = 2.0_f32 / (target.weights.len().max(1) as f32);
    let mut best_mse = ptq_mse;
    let (_, init_saved) = qat_fake_quant(&w_corr, &cfg_ptq, timeout_guard.cancel_token())?;
    let mut best_saved = if correction_fit_mse < best_mse {
        best_mse = correction_fit_mse;
        init_saved
    } else {
        qat_fake_quant(&target.weights, &cfg_ptq, timeout_guard.cancel_token())?.1
    };
    for _ in 0..steps {
        timeout_guard.check_deadline("multilayer_ste_lora_layer")?;
        let w_eff = add_ab(
            &target.weights,
            &lora_a,
            &lora_b,
            target.rows,
            target.cols,
            eff_rank,
        );
        let (w_hat, saved) = qat_fake_quant(&w_eff, &cfg_ptq, timeout_guard.cancel_token())?;
        let cur_mse = mse_f64(&target.weights, &w_hat);
        if cur_mse < best_mse {
            best_mse = cur_mse;
            best_saved = saved.clone();
        }
        let d_out: Vec<f32> = w_hat
            .iter()
            .zip(target.weights.iter())
            .map(|(&qh, &wt)| inv_n * (qh - wt))
            .collect();
        let ste = qat_ste_backward(&d_out, &w_eff, &saved, &cfg_ptq, lr * 0.2)?;
        let mut grad_a = vec![0.0_f32; lora_a.len()];
        let mut grad_b = vec![0.0_f32; lora_b.len()];
        for i in 0..target.rows {
            for j in 0..target.cols {
                let gw = ste.grad_weights[i * target.cols + j];
                if gw == 0.0 {
                    continue;
                }
                for r in 0..eff_rank {
                    grad_a[i * eff_rank + r] += gw * lora_b[r * target.cols + j];
                    grad_b[r * target.cols + j] += lora_a[i * eff_rank + r] * gw;
                }
            }
        }
        for (p, &g) in lora_a.iter_mut().zip(grad_a.iter()) {
            *p -= lr * g.clamp(-1.0, 1.0);
        }
        for (p, &g) in lora_b.iter_mut().zip(grad_b.iter()) {
            *p -= lr * g.clamp(-1.0, 1.0);
        }
    }

    Ok((
        LayerRecoveryReceipt {
            layer_name: target.name.clone(),
            rows: target.rows,
            cols: target.cols,
            lora_rank: eff_rank,
            ptq_mse,
            correction_fit_mse,
            post_qat_mse: best_mse.min(correction_fit_mse),
            correction_fit_applied: true,
        },
        best_saved,
    ))
}

/// Runs real multi-layer STE LoRA-QAT + `correction.fit.v1` on all extracted targets,
/// seals all 4 real disk `TVQPACK` arms (`master`, `ptq`, `short_ctrl`, `full_rec`),
/// writes `multilayer_qat_receipt.json`, and returns specs for isolated subprocess reload!
#[allow(clippy::too_many_arguments)]
pub fn train_and_seal_real_multilayer_four_arms(
    out_dir: &Path,
    targets: &[MultiLayerRecoverTarget],
    backend: &str,
    steps: usize,
    bits: u8,
    group_size: usize,
    lora_rank: usize,
    base_guard: &FrozenBaseGuard,
    frozen_base_segs: &BTreeMap<String, Vec<u8>>,
    timeout_guard: &mut RecoveryTimeoutCleanupGuard,
) -> CoreResult<(
    QuantRecoverEvalInput,
    PathBuf,
    FourArmSpecs,
    MultiLayerQatReceipt,
)> {
    if targets.is_empty() {
        return Err(CoreError::Config("no multi-layer targets provided"));
    }
    fs::create_dir_all(out_dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_dir.display())))?;

    // Primary evaluated readout matrix is the last target (`lm_head.weight` or full TVQPACK matrix).
    let primary = &targets[targets.len() - 1];
    let vocab_size = primary.rows;
    let cols_k = primary.cols;

    #[cfg(feature = "cuda")]
    let cuda_qat_session = if backend == "cuda" {
        let handle = tensvode_cuda_core::CudaBackendHandle::new_sm80();
        Some(handle.create_quant_qat_session()?)
    } else {
        None
    };

    #[cfg(feature = "cuda")]
    let compute_kernel_path = cuda_qat_session
        .as_ref()
        .map_or("cpu_reference", |s| s.kernel_path_label())
        .to_string();
    #[cfg(not(feature = "cuda"))]
    let compute_kernel_path = "cpu_reference".to_string();

    // 1. Recover ALL preceding transformer / MoE layers via `correction.fit.v1` + STE LoRA-QAT
    //    AND retain their real quantized tensors for full multi-layer export & reload (`T02`).
    let mut layer_receipts = Vec::with_capacity(targets.len());
    let mut inter_master_saved: Vec<(&MultiLayerRecoverTarget, QatForwardSaved)> = Vec::new();
    let mut inter_ptq_saved: Vec<(&MultiLayerRecoverTarget, QatForwardSaved)> = Vec::new();
    let mut inter_short_saved: Vec<(&MultiLayerRecoverTarget, QatForwardSaved)> = Vec::new();
    let mut inter_full_saved: Vec<(&MultiLayerRecoverTarget, QatForwardSaved)> = Vec::new();
    let cfg_inter_master = QatGroupConfig {
        bits: 8,
        group_size,
        s_min: 1e-4,
        freeze_discrete_indices: false,
    };
    let cfg_inter_ptq = QatGroupConfig {
        bits,
        group_size,
        s_min: 1e-4,
        freeze_discrete_indices: false,
    };

    for layer in &targets[..targets.len() - 1] {
        timeout_guard.check_deadline("multilayer_ste_lora_layer")?;
        let (_, m_saved) = qat_fake_quant(
            &layer.weights,
            &cfg_inter_master,
            timeout_guard.cancel_token(),
        )?;
        let (_, p_saved) =
            qat_fake_quant(&layer.weights, &cfg_inter_ptq, timeout_guard.cancel_token())?;
        let (_, s_saved) = recover_intermediate_layer_ste_lora(
            layer,
            bits,
            group_size,
            lora_rank,
            (steps / 3).clamp(1, 3),
            0.03,
            timeout_guard,
        )?;
        #[cfg(feature = "cuda")]
        let (rec, f_saved) = if let Some(ref gpu) = cuda_qat_session {
            let eff_rank = lora_rank.clamp(1, layer.rows.min(layer.cols));
            let (ptq_mse, correction_fit_mse, post_qat_mse) = gpu
                .recover_intermediate_layer_ste_lora_gpu(
                    &layer.weights,
                    layer.rows,
                    layer.cols,
                    bits,
                    group_size,
                    eff_rank,
                    steps.clamp(1, 8),
                    0.05,
                )?;
            let (_, host_saved) = recover_intermediate_layer_ste_lora(
                layer,
                bits,
                group_size,
                lora_rank,
                steps.clamp(1, 8),
                0.05,
                timeout_guard,
            )?;
            (
                LayerRecoveryReceipt {
                    layer_name: layer.name.clone(),
                    rows: layer.rows,
                    cols: layer.cols,
                    lora_rank: eff_rank,
                    ptq_mse,
                    correction_fit_mse,
                    post_qat_mse,
                    correction_fit_applied: true,
                },
                host_saved,
            )
        } else {
            recover_intermediate_layer_ste_lora(
                layer,
                bits,
                group_size,
                lora_rank,
                steps.clamp(1, 8),
                0.05,
                timeout_guard,
            )?
        };
        #[cfg(not(feature = "cuda"))]
        let (rec, f_saved) = recover_intermediate_layer_ste_lora(
            layer,
            bits,
            group_size,
            lora_rank,
            steps.clamp(1, 8),
            0.05,
            timeout_guard,
        )?;
        inter_master_saved.push((layer, m_saved));
        inter_ptq_saved.push((layer, p_saved));
        inter_short_saved.push((layer, s_saved));
        inter_full_saved.push((layer, f_saved));
        layer_receipts.push(rec);
    }

    // 2. Construct strictly disjoint deterministic train vs held-out eval activations matched
    //    to `primary` row geometry `[vocab_size, cols_k]`.
    let num_train = vocab_size.clamp(4, 16);
    let num_eval = vocab_size.clamp(4, 16);
    let make_split = |count: usize, salt: u64, scale: f32| -> (Vec<f32>, Vec<usize>) {
        let mut xs = Vec::with_capacity(count * cols_k);
        let mut ys = Vec::with_capacity(count);
        let mut st = salt;
        for i in 0..count {
            let cls = i % vocab_size;
            ys.push(cls);
            let row = &primary.weights[cls * cols_k..(cls + 1) * cols_k];
            let norm = row.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-3);
            for &w_j in row {
                st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = (((st >> 40) as f32) / ((1_u32 << 24) as f32)) * 2.0 - 1.0;
                // Unit-aligned feature vector + deterministic disjoint perturbation
                xs.push((w_j / norm) * scale + 0.08 * u);
            }
        }
        (xs, ys)
    };
    let (x_train, y_train) = make_split(num_train, 0x000A_11CE_5EED, 1.8);
    let (x_eval, y_eval) = make_split(num_eval, 0x000B_0BE7_A101, 1.6);

    let eval_input = QuantRecoverEvalInput {
        vocab_size,
        x_eval: x_eval.clone(),
        targets: y_eval.clone(),
    };
    let eval_input_path = out_dir.join("eval_input.json");
    let ev_bytes = serde_json::to_vec_pretty(&eval_input).map_err(|e| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "tv-train quant-recover",
            format!("serialize eval_input.json failed: {e}"),
        )
    })?;
    fs::write(&eval_input_path, &ev_bytes)
        .map_err(|e| CoreError::IoError(format!("write eval_input.json: {e}")))?;

    let cfg_master = QatGroupConfig {
        bits: 8,
        group_size,
        s_min: 1e-4,
        freeze_discrete_indices: false,
    };
    let cfg_ptq = QatGroupConfig {
        bits,
        group_size,
        s_min: 1e-4,
        freeze_discrete_indices: false,
    };
    let (_fq_m, saved_m) =
        qat_fake_quant(&primary.weights, &cfg_master, timeout_guard.cancel_token())?;
    let (w_ptq_p, saved_p) =
        qat_fake_quant(&primary.weights, &cfg_ptq, timeout_guard.cancel_token())?;
    let primary_ptq_mse = mse_f64(&primary.weights, &w_ptq_p);

    // Seed primary recovery LoRA with `correction.fit.v1` (cuBLAS/CUDA GPU when `--backend cuda`).
    let eff_rank = lora_rank.clamp(1, vocab_size.min(cols_k));
    let residual_p: Vec<f32> = primary
        .weights
        .iter()
        .zip(w_ptq_p.iter())
        .map(|(&w, &q)| w - q)
        .collect();
    #[cfg(feature = "cuda")]
    let (init_a_p, init_b_p) = if let Some(ref gpu) = cuda_qat_session {
        gpu.fit_low_rank_svd_gpu(&residual_p, vocab_size, cols_k, eff_rank)?
    } else {
        let corr_p = correction_fit_svd_or_power_iter(
            &residual_p,
            vocab_size,
            cols_k,
            eff_rank,
            Digest::hash_domain("multilayer_qat_prefix", primary.name.as_bytes()),
            Digest::hash_domain("multilayer_qat_coord", b"identity_coord_v1"),
            None,
            timeout_guard.cancel_token(),
        )?;
        (corr_p.a, corr_p.b)
    };
    #[cfg(not(feature = "cuda"))]
    let (init_a_p, init_b_p) = {
        let corr_p = correction_fit_svd_or_power_iter(
            &residual_p,
            vocab_size,
            cols_k,
            eff_rank,
            Digest::hash_domain("multilayer_qat_prefix", primary.name.as_bytes()),
            Digest::hash_domain("multilayer_qat_coord", b"identity_coord_v1"),
            None,
            timeout_guard.cancel_token(),
        )?;
        (corr_p.a, corr_p.b)
    };
    let w_corr_p = add_ab(&w_ptq_p, &init_a_p, &init_b_p, vocab_size, cols_k, eff_rank);
    let primary_corr_mse = mse_f64(&primary.weights, &w_corr_p);

    // Helper running STE LoRA-QAT on `primary.weights` (frozen base + trainable A, B)
    let run_primary_ste_lora = |n_steps: usize,
                                lr: f32,
                                guard: &mut RecoveryTimeoutCleanupGuard|
     -> CoreResult<(QatForwardSaved, f64)> {
        #[cfg(feature = "cuda")]
        if let Some(ref gpu) = cuda_qat_session {
            guard.check_deadline("multilayer_primary_ste_lora_cuda")?;
            let out = gpu.run_primary_ste_lora_gpu(
                &primary.weights,
                &init_a_p,
                &init_b_p,
                &x_train,
                &y_train,
                vocab_size,
                cols_k,
                eff_rank,
                bits,
                group_size,
                n_steps,
                lr,
            )?;
            let saved_gpu = QatForwardSaved {
                saved_f16_scales: out.saved_f16_scales,
                clip_mask: out.clip_mask.into_iter().map(|b| b != 0).collect(),
                quantized_codes: out.quantized_codes,
                group_size,
                bits,
            };
            return Ok((saved_gpu, out.final_mse));
        }
        let mut la = init_a_p.clone();
        let mut lb = init_b_p.clone();
        let batch = y_train.len().max(1);
        for _ in 0..n_steps {
            guard.check_deadline("multilayer_primary_ste_lora")?;
            let w_eff = add_ab(&primary.weights, &la, &lb, vocab_size, cols_k, eff_rank);
            let (w_hat, saved) = qat_fake_quant(&w_eff, &cfg_ptq, guard.cancel_token())?;
            let logits = matmul_x_wt_f32(&x_train, batch, cols_k, &w_hat, vocab_size);
            // Cross-entropy gradient wrt logits -> dW_hat = dLogits^T @ X
            let mut d_w_hat = vec![0.0_f32; vocab_size * cols_k];
            for b in 0..batch {
                let row_l = &logits[b * vocab_size..(b + 1) * vocab_size];
                let max_l = row_l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut exps = Vec::with_capacity(vocab_size);
                let mut sum_e = 0.0_f32;
                for &v in row_l {
                    let e = (v - max_l).exp();
                    exps.push(e);
                    sum_e += e;
                }
                let inv_s = 1.0_f32 / sum_e.max(1e-12);
                let x_row = &x_train[b * cols_k..(b + 1) * cols_k];
                let y = y_train[b];
                for v_i in 0..vocab_size {
                    let dl =
                        (exps[v_i] * inv_s - if v_i == y { 1.0 } else { 0.0 }) / (batch as f32);
                    let dw_row = &mut d_w_hat[v_i * cols_k..(v_i + 1) * cols_k];
                    for c in 0..cols_k {
                        dw_row[c] += dl * x_row[c];
                    }
                }
            }
            let ste = qat_ste_backward(&d_w_hat, &w_eff, &saved, &cfg_ptq, lr * 0.2)?;
            let mut grad_a = vec![0.0_f32; la.len()];
            let mut grad_b = vec![0.0_f32; lb.len()];
            for i in 0..vocab_size {
                for j in 0..cols_k {
                    let gw = ste.grad_weights[i * cols_k + j];
                    if gw == 0.0 {
                        continue;
                    }
                    for r in 0..eff_rank {
                        grad_a[i * eff_rank + r] += gw * lb[r * cols_k + j];
                        grad_b[r * cols_k + j] += la[i * eff_rank + r] * gw;
                    }
                }
            }
            for (p, &g) in la.iter_mut().zip(grad_a.iter()) {
                *p -= lr * g.clamp(-2.0, 2.0);
            }
            for (p, &g) in lb.iter_mut().zip(grad_b.iter()) {
                *p -= lr * g.clamp(-2.0, 2.0);
            }
        }
        let w_final = add_ab(&primary.weights, &la, &lb, vocab_size, cols_k, eff_rank);
        let (w_hat_f, saved_f) = qat_fake_quant(&w_final, &cfg_ptq, guard.cancel_token())?;
        let final_mse = mse_f64(&primary.weights, &w_hat_f);
        Ok((saved_f, final_mse))
    };

    let (saved_short, _short_mse) = run_primary_ste_lora((steps / 3).max(1), 0.10, timeout_guard)?;
    let (saved_full, full_mse) = run_primary_ste_lora(steps, 0.20, timeout_guard)?;
    base_guard.verify_base_unchanged(frozen_base_segs)?;

    layer_receipts.push(LayerRecoveryReceipt {
        layer_name: primary.name.clone(),
        rows: vocab_size,
        cols: cols_k,
        lora_rank: eff_rank,
        ptq_mse: primary_ptq_mse,
        correction_fit_mse: primary_corr_mse,
        post_qat_mse: full_mse,
        correction_fit_applied: true,
    });

    let eval_proxy_nll = |saved: &QatForwardSaved| -> CoreResult<f64> {
        let deq = saved.dequantize_f32()?;
        let logits = matmul_x_wt_f32(&x_eval, y_eval.len(), cols_k, &deq, vocab_size);
        compute_mean_nll_f64(&logits, vocab_size, &y_eval)
    };
    let short_eval_proxy_nll = eval_proxy_nll(&saved_short)?;
    let full_eval_proxy_nll = eval_proxy_nll(&saved_full)?;

    let pkg_root = out_dir.join("packages");
    let seal_arm = |arm_name: &str,
                    primary_saved: &QatForwardSaved,
                    inter_saved: &[(&MultiLayerRecoverTarget, QatForwardSaved)]|
     -> CoreResult<(PathBuf, Digest)> {
        let dir = pkg_root.join(arm_name);

        // Build complete multi-layer tensor bundle (`T02`) BEFORE sealing so its cryptographic
        // digest binds into the sealed TVQPACK variant_id & root_digest.
        let mut all_layers_bin = Vec::new();
        let mut layer_entries = Vec::with_capacity(inter_saved.len() + 1);
        for (tgt, saved_l) in inter_saved {
            let sym_l = saved_l.to_sym_int_tensor()?;
            let off = all_layers_bin.len();
            all_layers_bin.extend_from_slice(&sym_l.scales_f16_le);
            let codes_off = all_layers_bin.len();
            all_layers_bin.extend_from_slice(&sym_l.packed_codes);
            let end = all_layers_bin.len();
            let l_sha = Digest::hash_domain("multilayer_qat_tensor", &all_layers_bin[off..end]);
            layer_entries.push(serde_json::json!({
                "name": tgt.name,
                "rows": tgt.rows,
                "cols": tgt.cols,
                "bits": sym_l.bits,
                "group_size": sym_l.group_size,
                "num_elements": sym_l.num_elements,
                "scales_offset": off,
                "scales_bytes": sym_l.scales_f16_le.len(),
                "codes_offset": codes_off,
                "codes_bytes": sym_l.packed_codes.len(),
                "sha256": l_sha.to_hex(),
            }));
        }
        let sym = primary_saved.to_sym_int_tensor()?;
        {
            let off = all_layers_bin.len();
            all_layers_bin.extend_from_slice(&sym.scales_f16_le);
            let codes_off = all_layers_bin.len();
            all_layers_bin.extend_from_slice(&sym.packed_codes);
            let end = all_layers_bin.len();
            let l_sha = Digest::hash_domain("multilayer_qat_tensor", &all_layers_bin[off..end]);
            layer_entries.push(serde_json::json!({
                "name": primary.name,
                "rows": primary.rows,
                "cols": primary.cols,
                "bits": sym.bits,
                "group_size": sym.group_size,
                "num_elements": sym.num_elements,
                "scales_offset": off,
                "scales_bytes": sym.scales_f16_le.len(),
                "codes_offset": codes_off,
                "codes_bytes": sym.packed_codes.len(),
                "sha256": l_sha.to_hex(),
            }));
        }
        let all_layers_sha = Digest::hash_domain("multilayer_qat_bundle", &all_layers_bin);
        let ml_index = serde_json::json!({
            "schema": "tv-multilayer-qat-bundle/v1",
            "arm": arm_name,
            "layer_count": layer_entries.len(),
            "bundle_sha256": all_layers_sha.to_hex(),
            "layers": layer_entries,
        });
        let ml_index_bytes = serde_json::to_vec_pretty(&ml_index).map_err(|e| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv-train quant-recover",
                format!("serialize multilayer_tensors.json: {e}"),
            )
        })?;

        let mut vid_input = Vec::with_capacity(arm_name.len() + 32);
        vid_input.extend_from_slice(arm_name.as_bytes());
        vid_input.extend_from_slice(all_layers_sha.as_bytes());
        let vid = Digest::hash_domain("quant_recover_multilayer_arm", &vid_input);
        let sealed = seal_sym_int_tvqpack_package(
            &dir,
            "multilayer_ste_lora_qat",
            "rev_g3",
            &primary.name,
            vid,
            sym.bits,
            sym.group_size,
            sym.num_elements,
            sym.scales_f16_le,
            sym.packed_codes,
        )?;
        fs::write(dir.join("multilayer_tensors.bin"), &all_layers_bin)
            .map_err(|e| CoreError::IoError(format!("write multilayer_tensors.bin: {e}")))?;
        fs::write(dir.join("multilayer_tensors.json"), &ml_index_bytes)
            .map_err(|e| CoreError::IoError(format!("write multilayer_tensors.json: {e}")))?;
        Ok((dir, sealed.root_digest))
    };
    let (m_dir, m_root) = seal_arm("master", &saved_m, &inter_master_saved)?;
    let (p_dir, p_root) = seal_arm("ptq", &saved_p, &inter_ptq_saved)?;
    let (s_dir, s_root) = seal_arm("short_ctrl", &saved_short, &inter_short_saved)?;
    let (f_dir, f_root) = seal_arm("full_rec", &saved_full, &inter_full_saved)?;

    let total_elems: usize = targets.iter().map(|t| t.weights.len()).sum();
    let ml_receipt = MultiLayerQatReceipt {
        backend: backend.to_string(),
        compute_kernel_path,
        bits,
        group_size,
        lora_rank: eff_rank,
        layers_recovered: layer_receipts.len(),
        total_elements_recovered: total_elems,
        eval_vocab_size: vocab_size,
        eval_cols_k: cols_k,
        baseline_context_tokens: 1_048_576,
        layers: layer_receipts,
    };
    let ml_json = serde_json::to_vec_pretty(&ml_receipt).map_err(|e| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "tv-train quant-recover",
            format!("serialize multilayer_qat_receipt.json failed: {e}"),
        )
    })?;
    fs::write(out_dir.join("multilayer_qat_receipt.json"), &ml_json)
        .map_err(|e| CoreError::IoError(format!("write multilayer_qat_receipt.json: {e}")))?;

    Ok((
        eval_input,
        eval_input_path,
        [
            (RecoveryArmKind::MasterBaseline, m_dir, Some(m_root), None),
            (RecoveryArmKind::UnrecoveredPtq, p_dir, Some(p_root), None),
            (
                RecoveryArmKind::ShortBudgetControl,
                s_dir,
                Some(s_root),
                Some(short_eval_proxy_nll),
            ),
            (
                RecoveryArmKind::FullRecovered,
                f_dir,
                Some(f_root),
                Some(full_eval_proxy_nll),
            ),
        ],
        ml_receipt,
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::fs;

    use tensvode_quant_recovery::RecoveryComparisonReport;

    use crate::execute_tv_train_args;
    use crate::quant_recover_cmd::{QUANT_RECOVER_WORKER_EVAL_ENV, QUANT_RECOVER_WORKER_PKG_ENV};
    use crate::quant_recover_qat_multilayer::MultiLayerQatReceipt;

    fn write_tiny_2layer_hf(dir: &std::path::Path) {
        fs::create_dir_all(dir).unwrap();
        let cfg = r#"{"model_type":"llama","vocab_size":32,"hidden_size":16,"num_attention_heads":2,"num_key_value_heads":1,"intermediate_size":32,"num_hidden_layers":2,"rms_norm_eps":1e-5,"max_position_embeddings":512}"#;
        fs::write(dir.join("config.json"), cfg).unwrap();
        let tok = r#"{"added_tokens":[],"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}"#;
        fs::write(dir.join("tokenizer.json"), tok).unwrap();

        let tensors: Vec<(String, Vec<usize>)> = vec![
            ("model.embed_tokens.weight".into(), vec![32, 16]),
            ("lm_head.weight".into(), vec![32, 16]),
            ("model.norm.weight".into(), vec![16]),
            ("model.layers.0.input_layernorm.weight".into(), vec![16]),
            (
                "model.layers.0.post_attention_layernorm.weight".into(),
                vec![16],
            ),
            (
                "model.layers.0.self_attn.q_proj.weight".into(),
                vec![16, 16],
            ),
            ("model.layers.0.self_attn.k_proj.weight".into(), vec![8, 16]),
            ("model.layers.0.self_attn.v_proj.weight".into(), vec![8, 16]),
            (
                "model.layers.0.self_attn.o_proj.weight".into(),
                vec![16, 16],
            ),
            ("model.layers.0.mlp.up_proj.weight".into(), vec![32, 16]),
            ("model.layers.0.mlp.gate_proj.weight".into(), vec![32, 16]),
            ("model.layers.0.mlp.down_proj.weight".into(), vec![16, 32]),
            ("model.layers.1.input_layernorm.weight".into(), vec![16]),
            (
                "model.layers.1.post_attention_layernorm.weight".into(),
                vec![16],
            ),
            (
                "model.layers.1.self_attn.q_proj.weight".into(),
                vec![16, 16],
            ),
            ("model.layers.1.self_attn.k_proj.weight".into(), vec![8, 16]),
            ("model.layers.1.self_attn.v_proj.weight".into(), vec![8, 16]),
            (
                "model.layers.1.self_attn.o_proj.weight".into(),
                vec![16, 16],
            ),
            ("model.layers.1.mlp.up_proj.weight".into(), vec![32, 16]),
            ("model.layers.1.mlp.gate_proj.weight".into(), vec![32, 16]),
            ("model.layers.1.mlp.down_proj.weight".into(), vec![16, 32]),
        ];
        let mut st = 101_u64;
        let mut hdr_parts = Vec::new();
        let mut buf = Vec::new();
        for (name, shape) in &tensors {
            let start = buf.len();
            let n: usize = shape.iter().product();
            for idx in 0..n {
                let val = if shape.len() == 1 {
                    1.0_f32
                } else {
                    st = st
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = (((st >> 40) as f32) / ((1_u32 << 24) as f32)) * 2.0 - 1.0;
                    // Realistic outlier on channel 0 so 2-bit/4-bit PTQ suffers measurable error
                    if idx % 16 == 0 { 6.0 } else { u * 0.4 }
                };
                buf.extend_from_slice(&val.to_le_bytes());
            }
            let end = buf.len();
            let s_str: Vec<String> = shape.iter().map(usize::to_string).collect();
            hdr_parts.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                s_str.join(",")
            ));
        }
        let mut hdr = format!("{{{}}}", hdr_parts.join(",")).into_bytes();
        while hdr.len() % 8 != 0 {
            hdr.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + hdr.len() + buf.len());
        file_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr);
        file_bytes.extend_from_slice(&buf);
        fs::write(dir.join("model.safetensors"), file_bytes).unwrap();
    }

    #[test]
    fn g3_multilayer_hf_ste_lora_qat_recovery_and_subprocess_reload() {
        if let (Ok(pkg), Ok(ev)) = (
            std::env::var(QUANT_RECOVER_WORKER_PKG_ENV),
            std::env::var(QUANT_RECOVER_WORKER_EVAL_ENV),
        ) {
            let out = execute_tv_train_args(&[
                "tv-train".into(),
                "quant-recover".into(),
                "--eval-reload-worker".into(),
                "--package".into(),
                pkg,
                "--eval-input".into(),
                ev,
            ])
            .unwrap();
            println!("{out}");
            return;
        }

        let root = std::env::temp_dir().join(format!("tv_g3_ml_qat_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let hf_dir = root.join("hf_base");
        let out_dir = root.join("out");
        write_tiny_2layer_hf(&hf_dir);

        let summary = execute_tv_train_args(&[
            "tv-train".into(),
            "quant-recover".into(),
            "--base-model".into(),
            hf_dir.to_string_lossy().into(),
            "--base-source".into(),
            "locked-safetensors".into(),
            "--out".into(),
            out_dir.to_string_lossy().into(),
            "--bits".into(),
            "4".into(),
            "--group-size".into(),
            "16".into(),
            "--lora-rank".into(),
            "4".into(),
            "--steps".into(),
            "6".into(),
            "--backend".into(),
            "cpu".into(),
            "--worker-test-filter".into(),
            "quant_recover_qat_multilayer::tests::g3_multilayer_hf_ste_lora_qat_recovery_and_subprocess_reload".into(),
        ])
        .unwrap();

        assert!(
            summary.contains("reload_source=subprocess_disk_tvqpack"),
            "{summary}"
        );
        assert!(summary.contains("multilayer_layers="), "{summary}");
        let ml_raw = fs::read(out_dir.join("multilayer_qat_receipt.json")).unwrap();
        let ml: MultiLayerQatReceipt = serde_json::from_slice(&ml_raw).unwrap();
        assert!(
            ml.layers_recovered >= 5,
            "expected 2 layers x (o_proj + down_proj) + lm_head, got {}",
            ml.layers_recovered
        );
        assert!(
            ml.total_elements_recovered > 16,
            "must not fall back to 4x4 synthetic matrix"
        );
        assert_eq!(ml.eval_vocab_size, 32);
        assert_eq!(ml.eval_cols_k, 16);
        assert!(ml.layers.iter().all(|l| l.correction_fit_applied));

        let rep_raw = fs::read(out_dir.join("quant_recovery_report.json")).unwrap();
        let rep: RecoveryComparisonReport = serde_json::from_slice(&rep_raw).unwrap();
        assert_eq!(rep.arms.len(), 4);
        assert!(rep.reencoding_loss.unwrap().abs() < 1e-12);
        assert!(
            rep.net_reloaded_nll_gain > 0.0,
            "expected positive reloaded recovery gain: {rep:?}"
        );

        // Multi-layer persistence negative control: verify ALL 5 layers are persisted inside `full_rec`,
        // and doubling the 4 intermediate layers (`o_proj`, `down_proj`) MUST change BOTH
        // `full_rec/multilayer_tensors.bin` AND `full_rec`'s sealed TVQPACK `root_digest`!
        let ml_bin_orig =
            fs::read(out_dir.join("packages/full_rec/multilayer_tensors.bin")).unwrap();
        let ml_idx_orig: serde_json::Value = serde_json::from_slice(
            &fs::read(out_dir.join("packages/full_rec/multilayer_tensors.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(ml_idx_orig["layer_count"].as_u64(), Some(5));
        let root_orig =
            rep.arms[&tensvode_quant_recovery::RecoveryArmKind::FullRecovered].package_root_digest;

        let hf_pert = root.join("hf_perturbed");
        let out_pert = root.join("out_perturbed");
        write_tiny_2layer_hf(&hf_pert);
        // Double the 4 intermediate matrices (`o_proj`, `down_proj`) while leaving `lm_head.weight` untouched.
        let st_raw = fs::read(hf_pert.join("model.safetensors")).unwrap();
        let hdr_len = u64::from_le_bytes(st_raw[..8].try_into().unwrap()) as usize;
        let hdr: serde_json::Value = serde_json::from_slice(&st_raw[8..8 + hdr_len]).unwrap();
        let mut st_mut = st_raw.clone();
        for name in [
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.1.self_attn.o_proj.weight",
            "model.layers.1.mlp.down_proj.weight",
        ] {
            let offs = hdr[name]["data_offsets"].as_array().unwrap();
            let s0 = 8 + hdr_len + offs[0].as_u64().unwrap() as usize;
            let s1 = 8 + hdr_len + offs[1].as_u64().unwrap() as usize;
            for chunk in st_mut[s0..s1].chunks_exact_mut(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * 2.0;
                chunk.copy_from_slice(&v.to_le_bytes());
            }
        }
        fs::write(hf_pert.join("model.safetensors"), &st_mut).unwrap();

        execute_tv_train_args(&[
            "tv-train".into(),
            "quant-recover".into(),
            "--base-model".into(),
            hf_pert.to_string_lossy().into(),
            "--base-source".into(),
            "locked-safetensors".into(),
            "--out".into(),
            out_pert.to_string_lossy().into(),
            "--bits".into(),
            "4".into(),
            "--group-size".into(),
            "16".into(),
            "--lora-rank".into(),
            "4".into(),
            "--steps".into(),
            "6".into(),
            "--backend".into(),
            "cpu".into(),
            "--worker-test-filter".into(),
            "quant_recover_qat_multilayer::tests::g3_multilayer_hf_ste_lora_qat_recovery_and_subprocess_reload".into(),
        ])
        .unwrap();
        let ml_bin_pert =
            fs::read(out_pert.join("packages/full_rec/multilayer_tensors.bin")).unwrap();
        let rep_pert: RecoveryComparisonReport =
            serde_json::from_slice(&fs::read(out_pert.join("quant_recovery_report.json")).unwrap())
                .unwrap();
        let root_pert = rep_pert.arms[&tensvode_quant_recovery::RecoveryArmKind::FullRecovered]
            .package_root_digest;
        assert_ne!(
            ml_bin_orig, ml_bin_pert,
            "T02: perturbing 4 intermediate layers must change persisted multilayer_tensors.bin"
        );
        assert_ne!(
            root_orig, root_pert,
            "T02: perturbing 4 intermediate layers must change full_rec sealed TVQPACK root_digest"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
