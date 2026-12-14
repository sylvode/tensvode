//! `tensvode-trainer-cli` — Unified `tv-train` command-line entrypoint (`smoke | train | sft | dpo |
//! lora | qlora | distill | prune | eval | export | verify`) and sole architectural adapter bridging
//! `engine-sdk::EvalInspectionApi` to `distillation-core::TeacherPredictor`.

pub mod rsi_data;
pub mod rsi_eval;
pub mod rsi_export;
pub mod rsi_json;
pub mod rsi_lora;
pub mod rsi_lora_attn;
pub mod rsi_sft;

use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::RequestId;
use tensvode_dataset_core::{DatasetSplit, SecurityTrainingSample};
use tensvode_dataset_jsonl::{MalformedLinePolicy, parse_security_jsonl_stream};
use tensvode_distillation_core::{
    DistillationConfig, LayerTapSpec, TeacherPrediction, TeacherPredictor,
};
use tensvode_distillation_online::run_online_distillation_step;
use tensvode_distillation_prune::wanda_output_channel_importance;
use tensvode_distributed_core::SingleProcessComm;
use tensvode_engine_core::{ClassifyRequest, LengthOverflowPolicy, TensvodeEngine};
use tensvode_engine_sdk::{EvalInspectionApi, create_tier0_engine};
use tensvode_export_core::{ExportRequest, export_signed_safetensors_directory};
use tensvode_export_verify::verify_exported_artifact_against_reference;
use tensvode_finetune_core::LoraHyperparams;
use tensvode_finetune_lora::{init_dora_branch, lora_forward_and_backward};
use tensvode_finetune_preference::dpo_loss_and_grads;
use tensvode_finetune_qlora::FrozenNf4BaseMatrix;
use tensvode_finetune_sft::{ChatRole, TokenizedChatTurn, build_multiturn_assistant_sft};
use tensvode_loader_manifest::sha2::{hex_lower, sha256};
use tensvode_trainer_config::TrainerConfig;
use tensvode_trainer_eval::evaluate_fpr_clopper_pearson_95;
use tensvode_trainer_loop::HybridTrainerDriver;

use rsi_data::ingest_prx_trajectory_jsonl;
use rsi_eval::{run_real_classification_eval, run_real_generation_eval};
use rsi_export::{export_candidate_artifact, verify_exported_candidate};
use rsi_lora::{RealLoraConfig, run_real_lora_training};
use rsi_sft::{RealSftConfig, TV_CKPT_KIND_RESUME, VersionedResumeCheckpoint, run_real_model_sft};

/// Sole architectural bridge adapting an in-process `TensvodeEngine` + `EvalInspectionApi` into
/// `distillation_core::TeacherPredictor` so `distillation-*` never depends on `engine-*`!
pub struct EngineSdkTeacherAdapter<'a> {
    engine: &'a TensvodeEngine,
    inspector: EvalInspectionApi<'a>,
}

impl<'a> EngineSdkTeacherAdapter<'a> {
    pub fn new(
        engine: &'a TensvodeEngine,
        allowed_layers: Vec<usize>,
        max_capture_bytes: usize,
    ) -> CoreResult<Self> {
        let inspector = EvalInspectionApi::new(engine, allowed_layers, max_capture_bytes)?;
        Ok(Self { engine, inspector })
    }
}

impl TeacherPredictor for EngineSdkTeacherAdapter<'_> {
    fn teacher_arch_id(&self) -> &str {
        &self.engine.model_config().arch_id
    }

    fn predict_no_grad(
        &self,
        payload: &[u8],
        tap_spec: &LayerTapSpec,
    ) -> CoreResult<TeacherPrediction> {
        let taps = self.inspector.capture_activations(
            payload,
            &tap_spec.capture_layers,
            tap_spec.capture_final_norm,
        )?;
        let cls = self.engine.classify(&ClassifyRequest {
            request_id: RequestId(1),
            payload: payload.to_vec(),
            overflow_policy: LengthOverflowPolicy::default_for_security_scan(
                self.engine.model_config().max_context_window as usize,
            ),
        })?;
        let vocab_size = cls.calibrated_probabilities.len().max(1);
        let logits: Vec<f32> = cls
            .calibrated_probabilities
            .iter()
            .map(|&p| p.max(1e-7).ln())
            .collect();
        Ok(TeacherPrediction {
            step_len: 1,
            vocab_size,
            logits,
            taps,
        })
    }
}

fn extract_opt_str<'a>(args: &'a [String], flag: &str) -> CoreResult<Option<&'a str>> {
    let prefix = format!("{flag}=");
    let mut i = 2_usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == flag {
            let v = args
                .get(i + 1)
                .map(String::as_str)
                .ok_or(CoreError::Config("missing value after CLI flag"))?;
            if v.is_empty() {
                return Err(CoreError::Config("empty value after CLI flag"));
            }
            return Ok(Some(v));
        }
        if let Some(v) = a.strip_prefix(&prefix) {
            if v.is_empty() {
                return Err(CoreError::Config("empty value after CLI flag="));
            }
            return Ok(Some(v));
        }
        i += 1;
    }
    Ok(None)
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().skip(2).any(|a| a == flag)
}

fn extract_dataset_arg(args: &[String]) -> CoreResult<Option<&str>> {
    if let Some(v) = extract_opt_str(args, "--dataset")? {
        return Ok(Some(v));
    }
    if let Some(v) = extract_opt_str(args, "-d")? {
        return Ok(Some(v));
    }
    let mut i = 2_usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a.starts_with("--") {
            if !a.contains('=') && !matches!(a, "--training-only" | "--strict" | "--demo-fpr") {
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if a.starts_with('-') {
            i += 2;
            continue;
        }
        return Ok(Some(a));
    }
    Ok(None)
}

fn build_causal_batch_from_sample(
    sample: &SecurityTrainingSample,
    vocab_size: usize,
    max_seq_len: usize,
) -> (Vec<u32>, Vec<Option<usize>>) {
    let toks: Vec<u32> = sample
        .raw_bytes
        .iter()
        .take(max_seq_len)
        .map(|&b| u32::from(b) % (vocab_size as u32))
        .collect();
    if toks.len() >= 2 {
        let inputs = toks[..toks.len() - 1].to_vec();
        let targets = toks[1..].iter().map(|&t| Some(t as usize)).collect();
        (inputs, targets)
    } else if toks.len() == 1 {
        (toks, vec![Some(sample.class_label % vocab_size)])
    } else {
        (vec![0], vec![Some(sample.class_label % vocab_size)])
    }
}

fn build_sft_batch_from_sample(
    sample: &SecurityTrainingSample,
    vocab_size: usize,
    max_seq_len: usize,
) -> CoreResult<(Vec<u32>, Vec<Option<usize>>)> {
    let user_limit = max_seq_len.saturating_sub(2).max(1);
    let mut user_tokens: Vec<u32> = sample
        .raw_bytes
        .iter()
        .take(user_limit)
        .map(|&b| u32::from(b) % (vocab_size as u32))
        .collect();
    if user_tokens.is_empty() {
        user_tokens.push(0);
    }
    let label_tok = (sample.class_label % vocab_size) as u32;
    let label_end = ((sample.class_label + 1) % vocab_size) as u32;
    let turns = [
        TokenizedChatTurn {
            role: ChatRole::User,
            tokens: user_tokens,
        },
        TokenizedChatTurn {
            role: ChatRole::Assistant,
            tokens: vec![label_tok, label_end],
        },
    ];
    build_multiturn_assistant_sft(&turns)
}

fn run_jsonl_dataset_training(
    subcmd: &str,
    dataset_path: &str,
    sft_mode: bool,
    args: &[String],
) -> CoreResult<String> {
    let raw = std::fs::read_to_string(dataset_path).map_err(|err| {
        CoreError::IoError(format!("failed to read dataset `{dataset_path}`: {err}"))
    })?;
    let report = parse_security_jsonl_stream(
        &raw,
        DatasetSplit::Train,
        MalformedLinePolicy::QuarantineBadLines,
    )?;
    if report.samples.is_empty() {
        return Err(CoreError::Config(
            "JSONL dataset contained zero valid samples",
        ));
    }

    let dataset_sha256 = hex_lower(&sha256(raw.as_bytes()));
    let micro_model_sha = hex_lower(&sha256(b"tensvode-micro-driver:v32-h8"));
    let seed = extract_opt_str(args, "--seed")?
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let run_id = extract_opt_str(args, "--run-id")?.unwrap_or("micro-run");
    let resume_ckpt = extract_opt_str(args, "--resume-ckpt")?;
    let save_ckpt = extract_opt_str(args, "--save-ckpt")?;
    let explicit_steps = extract_opt_str(args, "--steps")?
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| CoreError::Config("invalid --steps integer"))
        })
        .transpose()?;

    let vocab_size = 32_usize;
    let hidden_dim = 8_usize;
    let max_seq_len = 24_usize;
    let mut batches = Vec::with_capacity(report.samples.len());
    let mut total_supervised_tokens = 0_usize;
    for sample in &report.samples {
        let (inp, tgts) = if sft_mode {
            build_sft_batch_from_sample(sample, vocab_size, max_seq_len)?
        } else {
            build_causal_batch_from_sample(sample, vocab_size, max_seq_len)
        };
        total_supervised_tokens += tgts.iter().filter(|t| t.is_some()).count();
        batches.push((inp, tgts));
    }

    let epochs = 8_usize;
    let target_steps = explicit_steps.unwrap_or(batches.len() * epochs);
    let total_steps = extract_opt_str(args, "--total-steps")?
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(target_steps.max(8) as u64);
    let cfg = TrainerConfig {
        total_steps,
        warmup_steps: 1,
        peak_lr: 3e-2,
        min_lr: 3e-3,
        ..TrainerConfig::default()
    };
    let mut driver = HybridTrainerDriver::new(cfg, vocab_size, hidden_dim, seed as usize);
    let mut sampler_cursor = 0_usize;
    if let Some(rp) = resume_ckpt {
        let loaded = VersionedResumeCheckpoint::load_verified(
            Path::new(rp),
            Some(&micro_model_sha),
            Some(&dataset_sha256),
        )?;
        driver.restore_from_checkpoint(&loaded.inner);
        sampler_cursor = loaded.inner.sampler_cursor;
    }

    let mut initial_loss = 0.0_f64;
    let mut final_loss = 0.0_f64;
    let mut steps_executed = 0_usize;
    if explicit_steps.is_some() || resume_ckpt.is_some() {
        while (driver.global_step as usize) < target_steps {
            let (inp, tgts) = &batches[sampler_cursor % batches.len()];
            let rec = driver.run_step(inp, tgts, &SingleProcessComm)?;
            sampler_cursor += 1;
            steps_executed += 1;
            if steps_executed == 1 {
                initial_loss = rec.loss;
            }
            final_loss = rec.loss;
        }
    } else {
        for epoch in 0..epochs {
            let mut epoch_loss_sum = 0.0_f64;
            for (inp, tgts) in &batches {
                let rec = driver.run_step(inp, tgts, &SingleProcessComm)?;
                sampler_cursor += 1;
                epoch_loss_sum += rec.loss;
                steps_executed += 1;
            }
            let mean_epoch_loss = epoch_loss_sum / (batches.len() as f64);
            if epoch == 0 {
                initial_loss = mean_epoch_loss;
            }
            if epoch + 1 == epochs {
                final_loss = mean_epoch_loss;
            }
        }
    }

    if let Some(sp) = save_ckpt {
        let epoch_idx = (sampler_cursor / batches.len().max(1)) as u64;
        let ckpt = VersionedResumeCheckpoint {
            schema_version: 2,
            artifact_kind: TV_CKPT_KIND_RESUME.to_string(),
            model_sha256: micro_model_sha,
            dataset_sha256,
            seed,
            run_id: run_id.to_string(),
            inner: driver.to_checkpoint(epoch_idx, sampler_cursor),
        };
        ckpt.save_atomic(Path::new(sp))?;
    }

    if sft_mode {
        Ok(format!(
            "tv-train {subcmd}: mode=micro-regression dataset={dataset_path} samples={} quarantined={} supervised_tokens={total_supervised_tokens} steps={steps_executed} global_step={} cursor={sampler_cursor} loss_start={initial_loss:.6} loss_end={final_loss:.6}",
            report.samples.len(),
            report.quarantined_line_numbers.len(),
            driver.global_step,
        ))
    } else {
        Ok(format!(
            "tv-train {subcmd}: mode=micro-regression dataset={dataset_path} samples={} quarantined={} steps={steps_executed} global_step={} cursor={sampler_cursor} loss_start={initial_loss:.6} loss_end={final_loss:.6}",
            report.samples.len(),
            report.quarantined_line_numbers.len(),
            driver.global_step,
        ))
    }
}

pub fn execute_tv_train_args(args: &[String]) -> CoreResult<String> {
    let subcmd = args.get(1).map_or("smoke", String::as_str);
    match subcmd {
        "smoke" => {
            let cfg = TrainerConfig {
                total_steps: 10,
                warmup_steps: 2,
                peak_lr: 2e-2,
                min_lr: 2e-3,
                ..TrainerConfig::default()
            };
            let mut driver = HybridTrainerDriver::new(cfg, 16, 8, 0);
            let toks = [1_u32, 3, 5, 7];
            let tgts = [Some(3), Some(5), Some(7), Some(1)];
            let first = driver.run_step(&toks, &tgts, &SingleProcessComm)?.loss;
            let mut last = first;
            for _ in 1..6 {
                last = driver.run_step(&toks, &tgts, &SingleProcessComm)?.loss;
            }
            Ok(format!(
                "tv-train {subcmd}: steps=6 loss_start={first:.6} loss_end={last:.6}"
            ))
        }
        "ingest" => {
            let ds = extract_dataset_arg(args)?
                .ok_or(CoreError::Config("tv-train ingest requires --dataset <path>"))?;
            let manifest = extract_opt_str(args, "--manifest")?.map(Path::new);
            let training_only = has_flag(args, "--training-only");
            let raw = std::fs::read_to_string(ds)
                .map_err(|e| CoreError::IoError(format!("failed to read `{ds}`: {e}")))?;
            let rep = ingest_prx_trajectory_jsonl(&raw, manifest, training_only)?;
            if training_only {
                rep.require_trainable()?;
            }
            Ok(rep.summary_line(ds))
        }
        "train" => {
            if let Some(path) = extract_dataset_arg(args)? {
                return run_jsonl_dataset_training("train", path, false, args);
            }
            let cfg = TrainerConfig {
                total_steps: 10,
                warmup_steps: 2,
                peak_lr: 2e-2,
                min_lr: 2e-3,
                ..TrainerConfig::default()
            };
            let mut driver = HybridTrainerDriver::new(cfg, 16, 8, 0);
            let toks = [1_u32, 3, 5, 7];
            let tgts = [Some(3), Some(5), Some(7), Some(1)];
            let first = driver.run_step(&toks, &tgts, &SingleProcessComm)?.loss;
            let mut last = first;
            for _ in 1..6 {
                last = driver.run_step(&toks, &tgts, &SingleProcessComm)?.loss;
            }
            Ok(format!(
                "tv-train {subcmd}: mode=micro-regression steps=6 loss_start={first:.6} loss_end={last:.6}"
            ))
        }
        "sft" => {
            if let Some(model_path) = extract_opt_str(args, "--model")? {
                let ds = extract_dataset_arg(args)?
                    .ok_or(CoreError::Config("real SFT requires --dataset <prx.jsonl>"))?;
                let manifest = extract_opt_str(args, "--manifest")?.map(Path::new);
                let steps = extract_opt_str(args, "--steps")?
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(2);
                let max_seq_len = extract_opt_str(args, "--max-seq-len")?
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(128);
                let lr = extract_opt_str(args, "--lr")?
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(1e-3);
                let seed = extract_opt_str(args, "--seed")?
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(42);
                let run_id = extract_opt_str(args, "--run-id")?.unwrap_or("sft-run");
                let resume = extract_opt_str(args, "--resume-ckpt")?.map(Path::new);
                let save = extract_opt_str(args, "--save-ckpt")?.map(Path::new);
                let cfg = RealSftConfig {
                    steps,
                    max_seq_len,
                    lr,
                    seed,
                    run_id: run_id.to_string(),
                };
                let rep = run_real_model_sft(
                    Path::new(model_path),
                    Path::new(ds),
                    manifest,
                    &cfg,
                    resume,
                    save,
                )?;
                return Ok(format!(
                    "tv-train sft: mode=real-sft model={} base_sha256={} accepted={} quarantined={} rejected={} truncated_samples={} truncated_tokens={} zero_sup_skipped={} supervised_tokens={} steps={} global_step={} cursor={} loss_start={:.6} loss_end={:.6} param_l2_delta={:.6}",
                    rep.model_id,
                    &rep.base_sha256[..12],
                    rep.accepted_samples,
                    rep.quarantined_samples,
                    rep.rejected_samples,
                    rep.truncated_samples,
                    rep.truncated_tokens,
                    rep.zero_supervised_skipped,
                    rep.total_supervised_tokens,
                    rep.steps_executed,
                    rep.global_step,
                    rep.sampler_cursor,
                    rep.loss_start,
                    rep.loss_end,
                    rep.param_l2_delta,
                ));
            }
            if let Some(path) = extract_dataset_arg(args)? {
                return run_jsonl_dataset_training("sft", path, true, args);
            }
            let turns = [
                TokenizedChatTurn {
                    role: ChatRole::User,
                    tokens: vec![1, 2, 3],
                },
                TokenizedChatTurn {
                    role: ChatRole::Assistant,
                    tokens: vec![4, 5, 6],
                },
            ];
            let (inp, tgts) = build_multiturn_assistant_sft(&turns)?;
            let supervised = tgts.iter().filter(|t| t.is_some()).count();
            Ok(format!(
                "tv-train sft: mode=micro-regression seq_len={} supervised_assistant_tokens={supervised}",
                inp.len()
            ))
        }
        "dpo" => {
            let out = dpo_loss_and_grads(-1.4, -2.9, -1.8, -2.5, 0.2)?;
            Ok(format!(
                "tv-train dpo: loss={:.6} reward_margin={:.6}",
                out.loss, out.implicit_reward_margin
            ))
        }
        "lora" => {
            if let Some(model_path) = extract_opt_str(args, "--model")? {
                let ds = extract_dataset_arg(args)?
                    .ok_or(CoreError::Config("real LoRA requires --dataset <prx.jsonl>"))?;
                let out_dir = extract_opt_str(args, "--out")?
                    .ok_or(CoreError::Config("real LoRA requires --out <adapter-dir>"))?;
                let manifest = extract_opt_str(args, "--manifest")?.map(Path::new);
                let cfg = RealLoraConfig {
                    target_layer: extract_opt_str(args, "--target-layer")?
                        .unwrap_or("lm_head")
                        .to_string(),
                    rank: extract_opt_str(args, "--rank")?
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(4),
                    alpha: extract_opt_str(args, "--alpha")?
                        .and_then(|v| v.parse::<f32>().ok())
                        .unwrap_or(8.0),
                    steps: extract_opt_str(args, "--steps")?
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(6),
                    max_seq_len: extract_opt_str(args, "--max-seq-len")?
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(128),
                    lr: extract_opt_str(args, "--lr")?
                        .and_then(|v| v.parse::<f64>().ok())
                        .unwrap_or(5e-3),
                    seed: extract_opt_str(args, "--seed")?
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(42),
                    run_id: extract_opt_str(args, "--run-id")?
                        .unwrap_or("lora-run")
                        .to_string(),
                    artifact_id: extract_opt_str(args, "--artifact-id")?
                        .unwrap_or("lora-cand-1")
                        .to_string(),
                };
                let rep = run_real_lora_training(
                    Path::new(model_path),
                    Path::new(ds),
                    manifest,
                    Path::new(out_dir),
                    &cfg,
                )?;
                return Ok(format!(
                    "tv-train lora: mode=real-lora artifact_id={} base_model={} base_sha256={} adapter_sha256={} target_layer={} rank={} steps={} supervised_tokens={} loss_start={:.6} loss_end={:.6} lora_a_delta={:.6} lora_b_delta={:.6}",
                    rep.artifact_id,
                    rep.base_model_id,
                    &rep.base_sha256_after[..12],
                    &rep.adapter_sha256[..12],
                    rep.target_layer,
                    rep.rank,
                    rep.steps_executed,
                    rep.supervised_tokens,
                    rep.loss_start,
                    rep.loss_end,
                    rep.lora_a_delta_l2,
                    rep.lora_b_delta_l2,
                ));
            }
            let cfg = LoraHyperparams {
                rank: 4,
                alpha: 8.0,
                dropout: 0.0,
                target_modules: vec!["q_proj".to_string()],
            };
            let w = vec![0.1_f32; 8 * 8];
            let br = init_dora_branch("cli-dora", &w, 8, 8, &cfg)?;
            let (_y, grads) = lora_forward_and_backward(&[0.5; 8], &w, &[1.0; 8], 1, 8, 8, &br)?;
            Ok(format!(
                "tv-train lora: mode=micro-demo rank={} d_b_len={}",
                br.rank,
                grads.d_lora_b.len()
            ))
        }
        "qlora" => {
            let cfg = LoraHyperparams {
                rank: 4,
                alpha: 8.0,
                dropout: 0.0,
                target_modules: vec!["up_proj".to_string()],
            };
            let w = vec![0.25_f32; 16 * 8];
            let nf4 = FrozenNf4BaseMatrix::quantize_from_f32(&w, 16, 8, 32)?;
            let br = tensvode_finetune_lora::init_zero_b_lora_branch("cli-qlora", 16, 8, &cfg);
            let (_y, grads) = nf4.forward_and_backward_qlora(&[0.5; 16], &[1.0; 8], 1, &br)?;
            Ok(format!(
                "tv-train qlora: nf4_bytes={} dx_len={}",
                nf4.compressed_bytes(),
                grads.d_input.len()
            ))
        }
        "distill" => {
            let engine = create_tier0_engine();
            let teacher = EngineSdkTeacherAdapter::new(&engine, vec![0], 65_536)?;
            let tap = LayerTapSpec {
                capture_final_norm: true,
                capture_layers: vec![0],
                max_capture_floats: 4096,
            };
            let probe = teacher.predict_no_grad(b"ALERT sshd failed root login", &tap)?;
            let student_logits = vec![0.0_f32; probe.vocab_size];
            let res = run_online_distillation_step(
                &teacher,
                b"ALERT sshd failed root login",
                &tap,
                &student_logits,
                None,
                &[Some(1 % probe.vocab_size)],
                &DistillationConfig::default(),
            )?;
            Ok(format!(
                "tv-train distill: teacher={} total_loss={:.6} kl_loss={:.6}",
                teacher.teacher_arch_id(),
                res.total_loss,
                res.kl_loss
            ))
        }
        "prune" => {
            let scores =
                wanda_output_channel_importance(&[0.1, 2.5, 0.3, 1.8], &[1.0, 2.0], 2, 2)?;
            Ok(format!(
                "tv-train prune: wanda_scores=[{:.3},{:.3}]",
                scores[0], scores[1]
            ))
        }
        "eval" => {
            if let Some(ds) = extract_dataset_arg(args)? {
                let task = extract_opt_str(args, "--task")?.unwrap_or("classification");
                let model = extract_opt_str(args, "--model")?.map(Path::new);
                let adapter = extract_opt_str(args, "--adapter")?.map(Path::new);
                return match task {
                    "classification" => {
                        let fpr_gate = extract_opt_str(args, "--fpr-gate")?
                            .and_then(|v| v.parse::<f64>().ok())
                            .unwrap_or(0.001);
                        let rep = run_real_classification_eval(Path::new(ds), model, fpr_gate)?;
                        Ok(format!(
                            "tv-train eval: task=classification total={} benign_n={} threat_n={} fp={} tp={} upper95_fpr={:.6} fpr_gate={:.6} meets_gate={}",
                            rep.total_samples,
                            rep.benign_total,
                            rep.threat_total,
                            rep.false_positives,
                            rep.true_positives,
                            rep.upper95_fpr,
                            rep.max_allowed_fpr,
                            rep.meets_gate,
                        ))
                    }
                    "generation" => {
                        let m = model.ok_or(CoreError::Config(
                            "generation eval requires explicit --model <hf-dir>",
                        ))?;
                        let max_new = extract_opt_str(args, "--max-new-tokens")?
                            .and_then(|v| v.parse::<usize>().ok())
                            .unwrap_or(16);
                        let rep = run_real_generation_eval(Path::new(ds), m, adapter, max_new)?;
                        Ok(format!(
                            "tv-train eval: task=generation total={} supervised_tokens={} val_loss={:.6} ppl={:.4} exact_matches={} task_score={:.4}",
                            rep.total_samples,
                            rep.supervised_tokens,
                            rep.mean_val_loss,
                            rep.perplexity,
                            rep.exact_matches,
                            rep.task_score,
                        ))
                    }
                    _ => Err(CoreError::Config(
                        "unknown eval --task (expected classification or generation)",
                    )),
                };
            }
            if has_flag(args, "--strict") {
                return Err(CoreError::Config(
                    "strict eval requires --dataset <path> (demo fixed-parameter FPR rejected)",
                ));
            }
            let gate = evaluate_fpr_clopper_pearson_95(0, 3000, 0.001)?;
            Ok(format!(
                "tv-train eval: mode=demo-fixed benign_n={} upper95_fpr={:.6} meets_0.1pct={}",
                gate.benign_total, gate.clopper_pearson_upper_95, gate.meets_thousandth_gate
            ))
        }
        "export" => {
            if let Some(cand) = extract_opt_str(args, "--candidate")? {
                let out_dir = extract_opt_str(args, "--out")?
                    .ok_or(CoreError::Config("tv-train export --candidate requires --out <dir>"))?;
                let base_model = extract_opt_str(args, "--base-model")?.map(Path::new);
                let run_id = extract_opt_str(args, "--run-id")?.unwrap_or("export-run");
                let probe = extract_opt_str(args, "--probe")?.unwrap_or("Explain TCP in 3 words.");
                let rep = export_candidate_artifact(
                    Path::new(cand),
                    base_model,
                    Path::new(out_dir),
                    run_id,
                    probe,
                )?;
                return Ok(format!(
                    "tv-train export: mode=candidate artifact_id={} kind={} run_id={} parent_base_sha256={} candidate_sha256={} tolerance={} out={}",
                    rep.artifact_id,
                    rep.artifact_kind,
                    rep.run_id,
                    &rep.parent_base_sha256[..rep.parent_base_sha256.len().min(12)],
                    &rep.candidate_sha256[..rep.candidate_sha256.len().min(12)],
                    rep.tolerance,
                    rep.out_dir,
                ));
            }
            if has_flag(args, "--strict") {
                return Err(CoreError::Config(
                    "strict export requires --candidate <path> --out <dir> (refusing Tier-0 fallback)",
                ));
            }
            run_legacy_tier0_export_verify("export")
        }
        "verify" => {
            if let Some(art) = extract_opt_str(args, "--artifact")? {
                let base_model = extract_opt_str(args, "--base-model")?.map(Path::new);
                let ref_cand = extract_opt_str(args, "--reference-candidate")?.map(Path::new);
                let rep = verify_exported_candidate(Path::new(art), base_model, ref_cand)?;
                return Ok(format!(
                    "tv-train verify: mode=candidate verified=true artifact_id={} kind={} candidate_sha256={} max_abs_diff={:.8} tolerance={} probe_exact={}",
                    rep.artifact_id,
                    rep.artifact_kind,
                    &rep.candidate_sha256[..rep.candidate_sha256.len().min(12)],
                    rep.max_abs_diff,
                    rep.tolerance,
                    rep.probe_exact_match,
                ));
            }
            if has_flag(args, "--strict") {
                return Err(CoreError::Config(
                    "strict verify requires --artifact <dir> (refusing Tier-0 fallback)",
                ));
            }
            run_legacy_tier0_export_verify("verify")
        }
        "--help" | "-h" | "help" => Ok(concat!(
            "tv-train (Tensvode ",
            env!("CARGO_PKG_VERSION"),
            ") — subcommands: smoke | ingest | train | sft | dpo | lora | qlora | distill | prune | eval | export | verify | help"
        )
        .to_string()),
        _ => Ok(format!(
            "tv-train unknown subcommand `{subcmd}`; run `tv-train help`"
        )),
    }
}

fn run_legacy_tier0_export_verify(subcmd: &str) -> CoreResult<String> {
    let ref_engine = create_tier0_engine();
    let dir = std::env::temp_dir().join("tv_train_cli_export_verify");
    let _ = std::fs::remove_dir_all(&dir);
    let tensors = ref_engine.model().collect_named_tensors();
    let req = ExportRequest {
        model_family: ref_engine.model_config().arch_id.clone(),
        key_id: "sylvode-cli-k1".to_string(),
        embedding_space_id: ref_engine.model_config().embedding_space_id.clone(),
        classify_temperature: ref_engine.model().heads.classify_temperature,
        anomaly_threshold: ref_engine.model().heads.anomaly_threshold,
        signing_seed: [0x5A_u8; 32],
    };
    let signed = export_signed_safetensors_directory(&tensors, &req, &dir)?;
    let rep = verify_exported_artifact_against_reference(
        &dir,
        "sylvode-cli-k1",
        signed.signer_pubkey,
        &ref_engine,
        &[b"INFO systemd ok", b"ALERT waf sqli union select"],
        0.9999,
    )?;
    let _ = std::fs::remove_dir_all(&dir);
    Ok(format!(
        "tv-train {subcmd}: mode=tier0-demo verified=true cosine={:.6} topk_match={}",
        rep.min_same_id_embedding_cosine, rep.legacy_topk_exact_match
    ))
}

#[cfg(test)]
#[path = "rsi_tests.rs"]
mod rsi_tests;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn tv_train_cli_executes_all_ten_training_distillation_and_export_subcommands() {
        for cmd in [
            "smoke", "sft", "dpo", "lora", "qlora", "distill", "prune", "eval", "verify", "help",
        ] {
            let out = execute_tv_train_args(&["tv-train".to_string(), cmd.to_string()]).unwrap();
            assert!(!out.is_empty(), "empty output for {cmd}");
        }
    }

    fn extract_metric_f64(output: &str, key: &str) -> f64 {
        let token = output
            .split_whitespace()
            .find(|part| part.starts_with(key))
            .unwrap();
        token[key.len()..].parse::<f64>().unwrap()
    }

    #[test]
    fn tv_train_cli_ingests_external_jsonl_dataset_and_converges_loss() {
        let dir = std::env::temp_dir().join(format!("tv_train_cli_jsonl_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let jsonl_path = dir.join("security_logs.jsonl");
        let content = concat!(
            "{\"sample_id\":1,\"event_group_id\":\"ssh-1\",\"timestamp\":1710000001,\"label\":1,\"payload\":\"ALERT sshd failed root login from 10.0.0.5\"}\n",
            "{\"sample_id\":2,\"event_group_id\":\"waf-1\",\"timestamp\":1710000002,\"label\":2,\"payload\":\"ALERT waf sqli union select users\"}\n",
            "{CORRUPT_JSONL_RECORD}\n",
            "{\"sample_id\":3,\"event_group_id\":\"sys-1\",\"timestamp\":1710000003,\"label\":0,\"payload\":\"INFO systemd health check passed\"}\n"
        );
        std::fs::write(&jsonl_path, content).unwrap();
        let path_str = jsonl_path.to_string_lossy().to_string();

        // 1. `tv-train train --dataset <path>`
        let train_out = execute_tv_train_args(&[
            "tv-train".to_string(),
            "train".to_string(),
            "--dataset".to_string(),
            path_str.clone(),
        ])
        .unwrap();
        assert!(
            train_out.contains("samples=3"),
            "unexpected output: {train_out}"
        );
        assert!(
            train_out.contains("quarantined=1"),
            "unexpected output: {train_out}"
        );
        let train_start = extract_metric_f64(&train_out, "loss_start=");
        let train_end = extract_metric_f64(&train_out, "loss_end=");
        assert!(
            train_end < train_start,
            "expected train loss convergence: {train_start} -> {train_end}"
        );

        // 2. Positional `tv-train train <path>`
        let pos_out = execute_tv_train_args(&[
            "tv-train".to_string(),
            "train".to_string(),
            path_str.clone(),
        ])
        .unwrap();
        assert!(
            pos_out.contains("samples=3"),
            "unexpected output: {pos_out}"
        );

        // 3. `tv-train sft --dataset <path>`
        let sft_out = execute_tv_train_args(&[
            "tv-train".to_string(),
            "sft".to_string(),
            "--dataset".to_string(),
            path_str,
        ])
        .unwrap();
        assert!(
            sft_out.contains("samples=3"),
            "unexpected output: {sft_out}"
        );
        assert!(
            sft_out.contains("supervised_tokens="),
            "unexpected output: {sft_out}"
        );
        let sft_start = extract_metric_f64(&sft_out, "loss_start=");
        let sft_end = extract_metric_f64(&sft_out, "loss_end=");
        assert!(
            sft_end < sft_start,
            "expected sft loss convergence: {sft_start} -> {sft_end}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
