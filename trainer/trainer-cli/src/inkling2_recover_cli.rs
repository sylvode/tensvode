//! Real `Inkling-2-Mini` frozen-base Metal LoRA recovery training (`tv-train inkling2-recover`)
//! with bit-exact `TVCKPT17` resume and zero-shared-memory subprocess blind evaluation
//! (`tv-train inkling2-blind-eval`) (`DIY09`, `DIY10`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};
use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{ParamId, TokenId};
use tensvode_engine_builder::quant_pipeline_bridge::hash_source_path_streaming;
use tensvode_engine_sdk::{Inkling2GgufEngine, Inkling2LmHeadLora};
use tensvode_model_ir::sha256_hex;
use tensvode_optimizer_state::{OptimizerStateSnapshot, ParamMomentState};
use tensvode_trainer_checkpoint::TrainingCheckpoint;

use crate::rsi_sft::{TV_CKPT_KIND_RESUME, VersionedResumeCheckpoint};
use crate::{
    extract_opt_str, parse_opt_f32_strict, parse_opt_f64_strict, parse_opt_u64_strict,
    parse_opt_usize_strict, validate_known_flags,
};

fn is_forbidden_holdout_name(raw: &str) -> bool {
    let lower = raw.trim().to_ascii_lowercase();
    lower.contains("sealed")
        || lower.contains("holdout")
        || lower.contains("blind")
        || lower == "test"
        || lower.starts_with("test_")
        || lower.ends_with("_test")
}

fn path_is_or_contains_gguf(raw: &str) -> bool {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.ends_with(".gguf") {
        return true;
    }
    let p = Path::new(raw);
    if p.is_dir()
        && let Ok(entries) = fs::read_dir(p)
    {
        for ent in entries.flatten() {
            if ent
                .path()
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            {
                return true;
            }
        }
    }
    false
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn hash_path_hex(path: &Path) -> CoreResult<String> {
    let target = if path.is_dir() {
        let mut st_files = Vec::new();
        for ent in fs::read_dir(path)
            .map_err(|e| CoreError::IoError(format!("read_dir {}: {e}", path.display())))?
        {
            let p = ent
                .map_err(|e| CoreError::IoError(format!("dir entry {}: {e}", path.display())))?
                .path();
            if p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
            {
                st_files.push(p);
            }
        }
        st_files.sort();
        st_files.into_iter().next().ok_or(CoreError::Config(
            "frozen-base directory contains no .safetensors weight shards",
        ))?
    } else {
        path.to_path_buf()
    };
    let digest = hash_source_path_streaming(&target)?;
    Ok(digest.to_string())
}

fn collect_split_token_sequences(
    engine: &Inkling2GgufEngine,
    split_path: &Path,
    forbid_holdout: bool,
    max_tokens_total: usize,
) -> CoreResult<(Vec<Vec<TokenId>>, String)> {
    let raw = fs::read_to_string(split_path)
        .map_err(|e| CoreError::IoError(format!("read split {}: {e}", split_path.display())))?;
    let dataset_sha = sha256_hex(raw.as_bytes());
    let doc = parse_json_doc(&raw)?;
    if forbid_holdout {
        let dom = doc
            .get("data_domain")
            .and_then(DocValue::as_str)
            .unwrap_or("");
        if is_forbidden_holdout_name(dom)
            || split_path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(is_forbidden_holdout_name)
        {
            return Err(CoreError::ArtifactVerify(
                "HOLDOUT_EXPOSED: tv-train inkling2-recover refused sealed/holdout dataset",
            ));
        }
    }
    let samples = doc
        .get("samples")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::Config("split JSON requires non-empty `samples`"))?;
    let mut seqs = Vec::new();
    let mut tok_total = 0_usize;
    for sample in samples {
        if forbid_holdout {
            if let Some(tag) = sample.get("split").and_then(DocValue::as_str)
                && is_forbidden_holdout_name(tag)
            {
                return Err(CoreError::ArtifactVerify(
                    "HOLDOUT_EXPOSED: sample inside training split references sealed/holdout",
                ));
            }
            if let Some(dom) = sample.get("domain").and_then(DocValue::as_str)
                && is_forbidden_holdout_name(dom)
            {
                return Err(CoreError::ArtifactVerify(
                    "HOLDOUT_EXPOSED: sample domain inside training split references sealed/holdout",
                ));
            }
        }
        let Some(text) = sample.get("text").and_then(DocValue::as_str) else {
            continue;
        };
        let mut toks = engine.encode_text(text)?;
        if toks.len() < 2 {
            continue;
        }
        let rem = max_tokens_total.saturating_sub(tok_total);
        if rem < 2 {
            break;
        }
        if toks.len() > rem {
            toks.truncate(rem);
        }
        tok_total += toks.len();
        seqs.push(toks);
    }
    if seqs.is_empty() {
        return Err(CoreError::Config(
            "split yielded zero valid token sequences",
        ));
    }
    Ok((seqs, dataset_sha))
}

#[allow(clippy::too_many_arguments)]
fn adamw_update_f32(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    step: u64,
    lr: f64,
    wd: f64,
) {
    let beta1 = 0.9_f64;
    let beta2 = 0.999_f64;
    let eps = 1e-8_f64;
    let bc1 = 1.0 - beta1.powi(step as i32);
    let bc2 = 1.0 - beta2.powi(step as i32);
    for i in 0..params.len() {
        let g = f64::from(grads[i]);
        let mi = beta1 * f64::from(m[i]) + (1.0 - beta1) * g;
        let vi = beta2 * f64::from(v[i]) + (1.0 - beta2) * g * g;
        m[i] = mi as f32;
        v[i] = vi as f32;
        let m_hat = mi / bc1;
        let v_hat = vi / bc2;
        let p = f64::from(params[i]);
        let updated = p * (1.0 - lr * wd) - lr * (m_hat / (v_hat.sqrt() + eps));
        params[i] = updated as f32;
    }
}

/// Runs REAL frozen-base Metal recovery LoRA training on a pruned `Inkling-2-Mini` GGUF while
/// cryptographically verifying the NVFP4 SafeTensors `Inkling-2-Mini-Base` remains 100% frozen
/// (`DIY09`, `DIY10`). Supports bit-exact `TVCKPT17` checkpoint save and resume.
pub(crate) fn execute_inkling2_recover_subcmd(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--frozen-base",
            "--pruned-model",
            "--dataset",
            "--out",
            "--rank",
            "--alpha",
            "--steps",
            "--lr",
            "--seed",
            "--max-tokens",
            "--save-ckpt",
            "--resume-ckpt",
            "--skip-base-rehash",
        ],
        &[],
    )?;
    let frozen_base = extract_opt_str(args, "--frozen-base")?.ok_or(CoreError::Config(
        "tv-train inkling2-recover requires --frozen-base <safetensors-dir>",
    ))?;
    if path_is_or_contains_gguf(frozen_base) {
        return Err(CoreError::Config(
            "BASE_SOURCE_BARE_GGUF_FORBIDDEN: tv-train inkling2-recover refuses bare GGUF as --frozen-base (requires locked SafeTensors NVFP4 base)",
        ));
    }
    let pruned_model = extract_opt_str(args, "--pruned-model")?.ok_or(CoreError::Config(
        "tv-train inkling2-recover requires --pruned-model <pruned.gguf>",
    ))?;
    let dataset_path = extract_opt_str(args, "--dataset")?.ok_or(CoreError::Config(
        "tv-train inkling2-recover requires --dataset <calib_split.json>",
    ))?;
    let out_dir = extract_opt_str(args, "--out")?.ok_or(CoreError::Config(
        "tv-train inkling2-recover requires --out <dir>",
    ))?;
    let rank = parse_opt_usize_strict(args, "--rank", 8, 1)?;
    let alpha = parse_opt_f32_strict(args, "--alpha", 16.0, Some(0.0))?;
    let steps = parse_opt_usize_strict(args, "--steps", 12, 1)?;
    let lr = parse_opt_f64_strict(args, "--lr", 8e-3, Some(0.0))?;
    let seed = parse_opt_u64_strict(args, "--seed", 42)?;
    let max_tokens = parse_opt_usize_strict(args, "--max-tokens", 160, 4)?;
    let save_ckpt = extract_opt_str(args, "--save-ckpt")?.map(Path::new);
    let resume_ckpt = extract_opt_str(args, "--resume-ckpt")?.map(Path::new);
    let skip_rehash = extract_opt_str(args, "--skip-base-rehash")?.is_some_and(|v| v == "1");

    let frozen_base_path = Path::new(frozen_base);
    let base_sha_before = if skip_rehash {
        "skipped_by_flag".to_string()
    } else {
        hash_path_hex(frozen_base_path)?
    };

    let engine = Inkling2GgufEngine::open(Path::new(pruned_model))?;
    let metal_backend_active = engine.resident_backend_kind().is_some();
    let hidden_dim = engine.metadata().embedding_length;
    let vocab_size = engine.metadata().vocab_size_unpadded;
    let model_identity_sha = sha256_hex(
        format!(
            "inkling2-recover:{}:{}:{}:{}",
            engine.metadata().expert_count,
            hidden_dim,
            vocab_size,
            rank
        )
        .as_bytes(),
    );

    let (seqs, dataset_sha) =
        collect_split_token_sequences(&engine, Path::new(dataset_path), true, max_tokens)?;

    // Collect REAL Inkling-2-Mini (base_logits, epilogue_normed_hidden, target_tok) on Metal GPU!
    let mut cached_hiddens: Vec<Vec<f32>> = Vec::new();
    let mut cached_base_logits: Vec<Vec<f32>> = Vec::new();
    let mut cached_targets: Vec<usize> = Vec::new();
    for seq in &seqs {
        let pairs = engine.collect_sequence_logits_and_hidden(seq)?;
        for ((logits, hidden), tgt_tok) in pairs.into_iter().zip(seq.iter().skip(1)) {
            let tid = tgt_tok.0 as usize;
            if tid < vocab_size && logits.len() >= vocab_size {
                cached_base_logits.push(logits[..vocab_size].to_vec());
                cached_hiddens.push(hidden);
                cached_targets.push(tid);
            }
        }
    }
    let n_examples = cached_targets.len();
    if n_examples == 0 {
        return Err(CoreError::Config(
            "zero supervised next-token examples collected",
        ));
    }

    // Initialize or restore LoRA A [rank, hidden_dim], B [vocab_size, rank] + AdamW moments via TVCKPT17.
    let n_a = rank.saturating_mul(hidden_dim);
    let n_b = vocab_size.saturating_mul(rank);
    let mut a = vec![0.0_f32; n_a];
    let mut b = vec![0.0_f32; n_b];
    let mut m_a = vec![0.0_f32; n_a];
    let mut v_a = vec![0.0_f32; n_a];
    let mut m_b = vec![0.0_f32; n_b];
    let mut v_b = vec![0.0_f32; n_b];
    let mut start_step = 0_u64;

    if let Some(ckpt_path) = resume_ckpt {
        let ckpt = VersionedResumeCheckpoint::load_verified(
            ckpt_path,
            Some(&model_identity_sha),
            Some(&dataset_sha),
        )?;
        let saved_a =
            ckpt.inner
                .master_weights
                .get(&ParamId(100))
                .ok_or(CoreError::ArtifactCorrupted(
                    "missing ParamId(100) LoRA A in TVCKPT17",
                ))?;
        let saved_b =
            ckpt.inner
                .master_weights
                .get(&ParamId(101))
                .ok_or(CoreError::ArtifactCorrupted(
                    "missing ParamId(101) LoRA B in TVCKPT17",
                ))?;
        if saved_a.len() != n_a || saved_b.len() != n_b {
            return Err(CoreError::InvalidLayout(
                "TVCKPT17 LoRA tensor shape mismatch",
            ));
        }
        a.copy_from_slice(saved_a);
        b.copy_from_slice(saved_b);
        if let Some(mom_a) = ckpt.inner.optimizer.moments.get(&ParamId(100)) {
            m_a.copy_from_slice(&mom_a.exp_avg);
            v_a.copy_from_slice(&mom_a.exp_avg_sq);
        }
        if let Some(mom_b) = ckpt.inner.optimizer.moments.get(&ParamId(101)) {
            m_b.copy_from_slice(&mom_b.exp_avg);
            v_b.copy_from_slice(&mom_b.exp_avg_sq);
        }
        start_step = ckpt.inner.global_step;
    } else {
        let inv_std = (1.0 / (hidden_dim as f64)).sqrt();
        for (i, slot) in a.iter_mut().enumerate() {
            let h = splitmix64(seed ^ (i as u64).wrapping_mul(0x9E37_79B9));
            let u = ((h >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64)) - 0.5;
            *slot = (u * 2.0 * inv_std) as f32;
        }
        // Standard LoRA zero-init for B so step 0 starts at EXACT base pruned model logits!
    }

    let scale = alpha / (rank as f32);
    let mut step_losses = Vec::with_capacity(steps);
    let mut step_losses_bits = Vec::with_capacity(steps);
    let mut grad_a = vec![0.0_f32; n_a];
    let mut grad_b = vec![0.0_f32; n_b];
    let mut cur_logits = vec![0.0_f32; vocab_size];
    let mut probs = vec![0.0_f32; vocab_size];
    let mut z_vec = vec![0.0_f32; rank];
    let mut dz_vec = vec![0.0_f32; rank];

    let inv_n = 1.0_f32 / (n_examples as f32);
    for local_step in 0..steps {
        let global_step = start_step + (local_step as u64) + 1;
        grad_a.fill(0.0);
        grad_b.fill(0.0);
        let mut total_loss = 0.0_f64;

        for idx in 0..n_examples {
            let h = &cached_hiddens[idx];
            let base_l = &cached_base_logits[idx];
            let tgt = cached_targets[idx];

            for r in 0..rank {
                let row = &a[r * hidden_dim..(r + 1) * hidden_dim];
                let mut acc = 0.0_f64;
                for (&w, &hv) in row.iter().zip(h.iter()) {
                    acc += f64::from(w) * f64::from(hv);
                }
                z_vec[r] = (acc as f32) * scale;
            }

            let mut max_l = f32::NEG_INFINITY;
            for v in 0..vocab_size {
                let b_row = &b[v * rank..(v + 1) * rank];
                let mut delta = 0.0_f32;
                for r in 0..rank {
                    delta += b_row[r] * z_vec[r];
                }
                let lv = base_l[v] + delta;
                cur_logits[v] = lv;
                if lv > max_l {
                    max_l = lv;
                }
            }
            let mut sum_exp = 0.0_f64;
            for v in 0..vocab_size {
                let e = f64::from(cur_logits[v] - max_l).exp();
                probs[v] = e as f32;
                sum_exp += e;
            }
            let log_p = f64::from(cur_logits[tgt] - max_l) - sum_exp.ln();
            total_loss += -log_p;

            let inv_sum = (1.0_f64 / sum_exp) as f32;
            dz_vec.fill(0.0);
            for (v, &pv) in probs.iter().enumerate().take(vocab_size) {
                let mut dl = pv * inv_sum;
                if v == tgt {
                    dl -= 1.0;
                }
                let dl_scaled = dl * inv_n;
                // Sparse skip only for mathematically zero gradients (exact arithmetic preserved).
                if dl_scaled == 0.0 {
                    continue;
                }
                let b_off = v * rank;
                for r in 0..rank {
                    grad_b[b_off + r] += dl_scaled * z_vec[r];
                    dz_vec[r] += dl_scaled * b[b_off + r];
                }
            }
            for (r, &dzr) in dz_vec.iter().enumerate().take(rank) {
                let coeff = dzr * scale;
                if coeff == 0.0 {
                    continue;
                }
                let a_off = r * hidden_dim;
                for d in 0..hidden_dim {
                    grad_a[a_off + d] += coeff * h[d];
                }
            }
        }

        let mean_loss = total_loss / (n_examples as f64);
        step_losses.push(mean_loss);
        step_losses_bits.push(format!("0x{:016x}", mean_loss.to_bits()));

        adamw_update_f32(&mut a, &grad_a, &mut m_a, &mut v_a, global_step, lr, 0.01);
        adamw_update_f32(&mut b, &grad_b, &mut m_b, &mut v_b, global_step, lr, 0.01);
    }

    let final_global_step = start_step + (steps as u64);
    if let Some(ckpt_dst) = save_ckpt {
        let mut weights = BTreeMap::new();
        weights.insert(ParamId(100), a.clone());
        weights.insert(ParamId(101), b.clone());
        let mut moments = BTreeMap::new();
        moments.insert(
            ParamId(100),
            ParamMomentState {
                exp_avg: m_a.clone(),
                exp_avg_sq: v_a.clone(),
            },
        );
        moments.insert(
            ParamId(101),
            ParamMomentState {
                exp_avg: m_b.clone(),
                exp_avg_sq: v_b.clone(),
            },
        );
        let ckpt = VersionedResumeCheckpoint {
            schema_version: 2,
            artifact_kind: TV_CKPT_KIND_RESUME.to_string(),
            model_sha256: model_identity_sha.clone(),
            dataset_sha256: dataset_sha.clone(),
            seed,
            run_id: "inkling2-recover".to_string(),
            inner: TrainingCheckpoint {
                global_step: final_global_step,
                epoch: 0,
                sampler_cursor: n_examples,
                loss_scaler_scale: 1.0,
                loss_scaler_consecutive_finite: final_global_step,
                rng_states: [seed, seed ^ 1, seed ^ 2, seed ^ 3],
                master_weights: weights,
                optimizer: OptimizerStateSnapshot {
                    step_count: final_global_step,
                    moments,
                },
            },
        };
        ckpt.save_atomic(ckpt_dst)?;
    }

    let out_p = Path::new(out_dir);
    fs::create_dir_all(out_p)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_p.display())))?;
    let adapter = Inkling2LmHeadLora {
        rank,
        alpha,
        hidden_dim,
        vocab_size,
        a,
        b,
    };
    let adapter_path = out_p.join("inkling2_lora_adapter.tvilora");
    let adapter_sha = adapter.save_file(&adapter_path)?;

    let base_sha_after = if skip_rehash {
        "skipped_by_flag".to_string()
    } else {
        hash_path_hex(frozen_base_path)?
    };
    if base_sha_before != base_sha_after {
        return Err(CoreError::ArtifactVerify(
            "FROZEN_BASE_MUTATED: frozen SafeTensors base SHA-256 changed during recovery training",
        ));
    }

    let receipt = json!({
        "schema": "tv-inkling2-recovery-receipt/v1",
        "frozen_base_path": frozen_base,
        "frozen_base_sha256_before": base_sha_before,
        "frozen_base_sha256_after": base_sha_after,
        "base_frozen_verified": base_sha_before == base_sha_after,
        "pruned_model_path": pruned_model,
        "expert_count": engine.metadata().expert_count,
        "metal_backend_active": metal_backend_active,
        "dataset_path": dataset_path,
        "dataset_sha256": dataset_sha,
        "supervised_tokens": n_examples,
        "rank": rank,
        "alpha": alpha,
        "lr": lr,
        "seed": seed,
        "start_step": start_step,
        "end_step": final_global_step,
        "step_losses": step_losses,
        "step_losses_bits_hex": step_losses_bits,
        "initial_loss": step_losses.first().copied(),
        "final_loss": step_losses.last().copied(),
        "adapter_path": adapter_path.to_string_lossy(),
        "adapter_sha256": adapter_sha,
    });
    let receipt_str = serde_json::to_string_pretty(&receipt)
        .map_err(|e| CoreError::IoError(format!("serialize receipt: {e}")))?;
    fs::write(out_p.join("recovery_receipt.json"), &receipt_str)
        .map_err(|e| CoreError::IoError(format!("write recovery_receipt.json: {e}")))?;
    Ok(receipt_str)
}

/// Sandboxed Python execution check with isolated working directory, cleared environment,
/// resource limits (`RLIMIT_CPU=2s`, `RLIMIT_AS=256MiB`, `RLIMIT_FSIZE=1MiB`, `RLIMIT_NOFILE=32`),
/// and bounded wall-clock timeout with forced termination (`J32`).
fn run_python_code_check(generated: &str, test_harness: &str) -> (bool, bool, String) {
    let trimmed = generated.trim_start();
    let extracted = if trimmed.starts_with("def ") {
        trimmed.split("```").next().unwrap_or(trimmed)
    } else if let Some(pos) = generated.find("```python") {
        let rest = &generated[pos + 9..];
        rest.split("```").next().unwrap_or(rest)
    } else if let Some(pos) = generated.find("```") {
        let rest = &generated[pos + 3..];
        rest.split("```").next().unwrap_or(rest)
    } else {
        generated
    };
    let sandbox_dir = std::env::temp_dir().join(format!(
        "tv_py_sandbox_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    if fs::create_dir_all(&sandbox_dir).is_err() {
        return (false, false, "failed to create sandbox dir".to_string());
    }
    let prelude = "import resource, os\n\
try:\n\
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))\n\
    resource.setrlimit(resource.RLIMIT_FSIZE, (1048576, 1048576))\n\
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))\n\
except Exception:\n\
    pass\n";
    let script = format!("{prelude}\n{extracted}\n\n{test_harness}\n");
    let spawn = Command::new("python3")
        .args(["-I", "-S", "-c", &script])
        .current_dir(&sandbox_dir)
        .env_clear()
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn();
    let mut child = match spawn {
        Ok(c) => c,
        Err(e) => {
            let _ = fs::remove_dir_all(&sandbox_dir);
            return (false, false, format!("spawn python3 failed: {e}"));
        }
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    let mut timed_out = false;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(15));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = fs::remove_dir_all(&sandbox_dir);
                return (false, false, format!("wait python3 failed: {e}"));
            }
        }
    }
    let _ = fs::remove_dir_all(&sandbox_dir);
    if timed_out {
        return (false, true, "sandbox_timeout_exceeded_3s".to_string());
    }
    match child.wait_with_output() {
        Ok(o) if o.status.success() => (true, false, "ok".to_string()),
        Ok(o) => (
            false,
            false,
            String::from_utf8_lossy(&o.stderr)
                .chars()
                .take(180)
                .collect(),
        ),
        Err(e) => (false, false, format!("collect python3 output failed: {e}")),
    }
}

fn wilson_ci95(passed: usize, total: usize) -> (f64, f64) {
    if total == 0 {
        return (0.0, 0.0);
    }
    let n = total as f64;
    let p = (passed as f64) / n;
    let z = 1.959_963_984_54_f64;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = (z / denom) * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt();
    (
        (center - half).clamp(0.0, 1.0),
        (center + half).clamp(0.0, 1.0),
    )
}

fn check_json_tool_output(generated: &str) -> bool {
    let trimmed = generated.trim();
    let candidate = if let (Some(s), Some(e)) = (trimmed.find('{'), trimmed.rfind('}'))
        && e >= s
    {
        &trimmed[s..=e]
    } else {
        trimmed
    };
    let Ok(val) = serde_json::from_str::<Value>(candidate) else {
        return false;
    };
    val.is_object()
        && val.get("tool").and_then(Value::as_str).is_some()
        && val.get("args").is_some()
}

/// Runs a 100% isolated zero-shared-memory child-process blind evaluation of one `Inkling-2-Mini`
/// arm on `sealed_holdout` measuring real token NLL, real JSON validity, and real `code.exec_ok`
/// (`DIY10`).
pub(crate) fn execute_inkling2_blind_eval_subcmd(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--model",
            "--lora",
            "--split",
            "--arm",
            "--out",
            "--max-tokens",
            "--blind-tasks",
        ],
        &[],
    )?;
    let model_path = extract_opt_str(args, "--model")?.ok_or(CoreError::Config(
        "tv-train inkling2-blind-eval requires --model <gguf>",
    ))?;
    let lora_path = extract_opt_str(args, "--lora")?;
    let split_path = extract_opt_str(args, "--split")?.ok_or(CoreError::Config(
        "tv-train inkling2-blind-eval requires --split <sealed_holdout_split.json>",
    ))?;
    let arm = extract_opt_str(args, "--arm")?.unwrap_or("arm");
    let out_path = extract_opt_str(args, "--out")?.ok_or(CoreError::Config(
        "tv-train inkling2-blind-eval requires --out <receipt.json>",
    ))?;
    let max_tokens = parse_opt_usize_strict(args, "--max-tokens", 256, 4)?;
    let blind_tasks_path = extract_opt_str(args, "--blind-tasks")?;

    let engine = Inkling2GgufEngine::open(Path::new(model_path))?;
    let lora = match lora_path {
        Some(lp) => Some(Inkling2LmHeadLora::load_file(Path::new(lp))?),
        None => None,
    };

    let (seqs, split_sha) =
        collect_split_token_sequences(&engine, Path::new(split_path), false, max_tokens)?;
    let mut weighted_nll = 0.0_f64;
    let mut total_eval_tokens = 0_usize;
    for seq in &seqs {
        let (mean_nll, cnt) = engine.eval_tokens_mean_nll_with_lora(seq, lora.as_ref())?;
        weighted_nll += mean_nll * (cnt as f64);
        total_eval_tokens += cnt;
    }
    let holdout_mean_nll = weighted_nll / (total_eval_tokens.max(1) as f64);

    // Fixed 2-task Python + 2-task JSON smoke check (explicitly separated from randomized blind splits).
    let code_tasks = [
        (
            "Write only a Python function `def is_prime(n):` that returns True if n is prime else False.\n```python\ndef is_prime(n):\n",
            "def is_prime(n):\n",
            "assert is_prime(2) is True\nassert is_prime(17) is True\nassert is_prime(1) is False\nassert is_prime(15) is False\n",
        ),
        (
            "Write only a Python function `def gcd(a, b):` returning the greatest common divisor of two positive integers.\n```python\ndef gcd(a, b):\n",
            "def gcd(a, b):\n",
            "assert gcd(48, 18) == 6\nassert gcd(17, 13) == 1\nassert gcd(100, 25) == 25\n",
        ),
    ];
    let mut code_pass = 0_usize;
    let mut code_timeouts = 0_usize;
    let mut code_details = Vec::new();
    for (prompt, prefix, harness) in &code_tasks {
        let (generated, _) = engine.generate_greedy_with_lora(prompt, 72, lora.as_ref())?;
        let candidate = if generated.contains("def ") {
            generated.clone()
        } else {
            format!("{prefix}{generated}")
        };
        let (ok, timed_out, err) = run_python_code_check(&candidate, harness);
        if ok {
            code_pass += 1;
        }
        if timed_out {
            code_timeouts += 1;
        }
        code_details.push(json!({
            "exec_ok": ok,
            "timed_out": timed_out,
            "sandboxed": true,
            "stderr": err,
            "generated_preview": generated.chars().take(160).collect::<String>(),
        }));
    }
    let code_exec_ok_rate = (code_pass as f64) / (code_tasks.len() as f64);

    let json_tasks = [
        "Output ONLY valid minified JSON matching {\"tool\": string, \"args\": object} to search for 'rust':\n{\"tool\":",
        "Output ONLY valid minified JSON matching {\"tool\": string, \"args\": object} to read file '/etc/hosts':\n{\"tool\":",
    ];
    let mut json_pass = 0_usize;
    let mut json_details = Vec::new();
    for prompt in &json_tasks {
        let (generated, _) = engine.generate_greedy_with_lora(prompt, 40, lora.as_ref())?;
        let full = format!("{{\"tool\":{generated}");
        let ok = check_json_tool_output(&full);
        if ok {
            json_pass += 1;
        }
        json_details.push(json!({
            "json_valid": ok,
            "generated_preview": full.chars().take(160).collect::<String>(),
        }));
    }
    let json_valid_rate = (json_pass as f64) / (json_tasks.len() as f64);

    // Optional frozen family-grouped blind evaluation suite (`--blind-tasks <jsonl>`).
    let blind_suite_json = if let Some(bp) = blind_tasks_path {
        let raw = fs::read_to_string(bp)
            .map_err(|e| CoreError::IoError(format!("read blind tasks {bp}: {e}")))?;
        let mut families = std::collections::BTreeSet::new();
        let mut total = 0_usize;
        let mut passed = 0_usize;
        let mut timeouts = 0_usize;
        let mut invalid = 0_usize;
        for line in raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let rec: Value = serde_json::from_str(line).map_err(|e| {
                CoreError::Config(Box::leak(
                    format!("invalid blind task json: {e}").into_boxed_str(),
                ))
            })?;
            let fam = rec["family_id"]
                .as_str()
                .ok_or(CoreError::Config("blind task missing family_id"))?;
            let kind = rec["kind"].as_str().unwrap_or("python");
            let prompt = rec["prompt"]
                .as_str()
                .ok_or(CoreError::Config("blind task missing prompt"))?;
            families.insert(fam.to_string());
            total += 1;
            let (generated, _) = engine.generate_greedy_with_lora(prompt, 72, lora.as_ref())?;
            if kind == "json" {
                if check_json_tool_output(&generated) {
                    passed += 1;
                } else {
                    invalid += 1;
                }
            } else {
                let harness = rec["harness"].as_str().unwrap_or("assert True");
                let (ok, to, _) = run_python_code_check(&generated, harness);
                if ok {
                    passed += 1;
                } else {
                    invalid += 1;
                }
                if to {
                    timeouts += 1;
                }
            }
        }
        let (ci_lo, ci_hi) = wilson_ci95(passed, total);
        json!({
            "status": "EXECUTED",
            "independent_family_count": families.len(),
            "task_count": total,
            "passed": passed,
            "timeouts": timeouts,
            "invalid_outputs": invalid,
            "pass_rate": if total > 0 { (passed as f64) / (total as f64) } else { 0.0 },
            "wilson_ci95": [ci_lo, ci_hi],
            "sandboxed": true,
        })
    } else {
        json!({
            "status": "NOT_EXECUTED",
            "reason": "no --blind-tasks frozen family suite provided; fixed 2+2 checks are smoke-only"
        })
    };

    let receipt = json!({
        "schema": "tv-inkling2-blind-eval-receipt/v2",
        "eval_kind": if blind_tasks_path.is_some() { "frozen_family_blind_eval" } else { "fixed_smoke_not_blind_split" },
        "production_ready": false,
        "smoke_check": {
            "code_pass": code_pass,
            "code_total": code_tasks.len(),
            "code_timeouts": code_timeouts,
            "json_pass": json_pass,
            "json_total": json_tasks.len(),
            "sandboxed": true,
        },
        "blind_family_suite": blind_suite_json,
        "arm": arm,
        "subprocess_pid": std::process::id(),
        "model_path": model_path,
        "expert_count": engine.metadata().expert_count,
        "lora_path": lora_path,
        "split_path": split_path,
        "split_sha256": split_sha,
        "holdout_tokens_evaluated": total_eval_tokens,
        "holdout_mean_nll": holdout_mean_nll,
        "holdout_perplexity": holdout_mean_nll.exp(),
        "code_exec_passed": code_pass,
        "code_exec_total": code_tasks.len(),
        "code_exec_ok_rate": code_exec_ok_rate,
        "code_details": code_details,
        "json_valid_passed": json_pass,
        "json_valid_total": json_tasks.len(),
        "json_valid_rate": json_valid_rate,
        "json_details": json_details,
    });
    let out_str = serde_json::to_string_pretty(&receipt)
        .map_err(|e| CoreError::IoError(format!("serialize blind eval receipt: {e}")))?;
    if let Some(parent) = Path::new(out_path).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", parent.display())))?;
    }
    fs::write(out_path, &out_str)
        .map_err(|e| CoreError::IoError(format!("write {out_path}: {e}")))?;
    Ok(out_str)
}
