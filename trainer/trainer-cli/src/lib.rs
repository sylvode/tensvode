//! `tensvode-trainer-cli` -- Unified `tv-train` command-line entrypoint (`smoke | train | sft | dpo |
//! lora | qlora | distill | prune | eval | export | verify`) and sole architectural adapter bridging
//! `engine-sdk::EvalInspectionApi` to `distillation-core::TeacherPredictor`.

pub mod capabilities_manifest;
pub mod compose_train;
pub mod evidence_b01_b10;
pub mod handoff_cli;
pub mod modular_ablation;
pub mod modular_cli;
pub mod recover_cli;
pub mod recover_model_io;
pub mod rsi_advanced_pt;
pub mod rsi_cli_eval_release;
pub mod rsi_cli_post_train;
pub mod rsi_contracts;
pub mod rsi_cuda_ddp;
pub mod rsi_cuda_grpo;
pub mod rsi_cuda_lora;
pub mod rsi_cuda_lora_multi;
pub mod rsi_cuda_train;
pub mod rsi_data;
pub mod rsi_dpo_lora;
pub mod rsi_eval;
pub mod rsi_export;
pub mod rsi_json;
pub mod rsi_lora;
pub mod rsi_lora_attn;
pub mod rsi_lora_multi;
pub mod rsi_m4_trainers;
pub mod rsi_m5_trainers;
pub mod rsi_metal_lora_multi;
pub mod rsi_post_train;
pub mod rsi_qlora;
pub mod rsi_rollout_grpo;
pub mod rsi_sft;
pub mod rsi_templates_scorer;
pub mod rsi_train_loop;
pub mod shard_schedule;

pub use shard_schedule::short_sha;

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
use rsi_eval::{
    run_real_classification_eval_with_adapter, run_real_generation_eval,
    write_classification_eval_json, write_eval_outcomes_jsonl, write_generation_eval_json,
};
use rsi_export::{export_candidate_artifact, verify_exported_candidate};
use rsi_lora::{RealLoraConfig, run_real_lora_training_with_ckpt};
use rsi_lora_multi::{
    MultiLayerLoraConfig, MultiLayerLoraScope, run_multilayer_lora_training_with_scope,
};
use rsi_post_train::{RealDpoConfig, run_real_dpo_training_with_ckpt};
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

pub(crate) fn extract_opt_str<'a>(args: &'a [String], flag: &str) -> CoreResult<Option<&'a str>> {
    let prefix = format!("{flag}=");
    let mut found: Option<&'a str> = None;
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
            if found.is_some() {
                return Err(CoreError::Config("duplicate CLI flag rejected"));
            }
            found = Some(v);
            i += 2;
            continue;
        }
        if let Some(v) = a.strip_prefix(&prefix) {
            if v.is_empty() {
                return Err(CoreError::Config("empty value after CLI flag="));
            }
            if found.is_some() {
                return Err(CoreError::Config("duplicate CLI flag rejected"));
            }
            found = Some(v);
        }
        i += 1;
    }
    Ok(found)
}

pub(crate) fn parse_opt_usize_strict(
    args: &[String],
    flag: &str,
    default: usize,
    min_val: usize,
) -> CoreResult<usize> {
    match extract_opt_str(args, flag)? {
        None => Ok(default),
        Some(raw) => {
            let v = raw
                .parse::<usize>()
                .map_err(|_| CoreError::Config("invalid unsigned integer CLI argument"))?;
            if v < min_val {
                return Err(CoreError::Config(
                    "CLI integer argument below minimum bound",
                ));
            }
            Ok(v)
        }
    }
}

pub(crate) fn parse_opt_u64_strict(args: &[String], flag: &str, default: u64) -> CoreResult<u64> {
    match extract_opt_str(args, flag)? {
        None => Ok(default),
        Some(raw) => raw
            .parse::<u64>()
            .map_err(|_| CoreError::Config("invalid u64 CLI argument")),
    }
}

pub(crate) fn parse_opt_f64_strict(
    args: &[String],
    flag: &str,
    default: f64,
    min_exclusive: Option<f64>,
) -> CoreResult<f64> {
    match extract_opt_str(args, flag)? {
        None => Ok(default),
        Some(raw) => {
            let v = raw
                .parse::<f64>()
                .map_err(|_| CoreError::Config("invalid floating-point CLI argument"))?;
            if !v.is_finite() {
                return Err(CoreError::Config("non-finite (NaN/Inf) CLI float rejected"));
            }
            if let Some(lo) = min_exclusive {
                if v <= lo {
                    return Err(CoreError::Config("CLI float argument out of allowed range"));
                }
            }
            Ok(v)
        }
    }
}

fn parse_opt_f32_strict(
    args: &[String],
    flag: &str,
    default: f32,
    min_exclusive: Option<f32>,
) -> CoreResult<f32> {
    let v = parse_opt_f64_strict(args, flag, f64::from(default), min_exclusive.map(f64::from))?;
    let vf = v as f32;
    if !vf.is_finite() {
        return Err(CoreError::Config("non-finite f32 CLI argument"));
    }
    Ok(vf)
}

/// Validates `--backend <cpu|cuda|metal>` fail-closed (`PT-01`, `R07`):
/// an explicit `--backend cuda` or `--backend metal` request NEVER silently falls back to CPU.
pub(crate) fn resolve_training_backend(
    args: &[String],
) -> CoreResult<(&'static str, &'static str)> {
    let req = extract_opt_str(args, "--backend")?.unwrap_or("cpu");
    match req.trim().to_ascii_lowercase().as_str() {
        "cpu" => Ok(("cpu", "cpu")),
        "cuda" => {
            rsi_cuda_lora::ensure_live_cuda_training_available()?;
            Ok(("cuda", "cuda"))
        }
        "metal" => {
            rsi_metal_lora_multi::ensure_live_metal_training_available()?;
            Ok(("metal", "metal"))
        }
        _ => Err(CoreError::Config(
            "unknown --backend value (expected cpu | cuda | metal)",
        )),
    }
}

pub(crate) fn validate_known_flags(
    args: &[String],
    allowed_value_flags: &[&str],
    allowed_bool_flags: &[&str],
) -> CoreResult<()> {
    let mut i = 2_usize;
    let mut seen_bools = std::collections::BTreeSet::new();
    while i < args.len() {
        let a = args[i].as_str();
        if a.starts_with('-') {
            let (flag_name, has_eq) = match a.split_once('=') {
                Some((k, _)) => (k, true),
                None => (a, false),
            };
            if allowed_bool_flags.contains(&flag_name) {
                if has_eq {
                    return Err(CoreError::Config(
                        "boolean CLI flag does not accept `=` value",
                    ));
                }
                if !seen_bools.insert(flag_name) {
                    return Err(CoreError::Config("duplicate boolean CLI flag rejected"));
                }
                i += 1;
                continue;
            }
            if allowed_value_flags.contains(&flag_name) {
                if !has_eq {
                    if i + 1 >= args.len() {
                        return Err(CoreError::Config("missing value after CLI flag"));
                    }
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            return Err(CoreError::Config("unknown CLI flag rejected"));
        }
        i += 1;
    }
    Ok(())
}

pub(crate) fn has_flag(args: &[String], flag: &str) -> bool {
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
            if !a.contains('=')
                && !matches!(a, "--training-only" | "--strict" | "--demo-fpr" | "--demo")
            {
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
        if loaded.schema_version >= 2 && loaded.seed != seed {
            return Err(CoreError::Config(
                "resume checkpoint seed differs from live --seed; refusing resume",
            ));
        }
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
        "compose" => compose_train::execute_tv_train_compose(args),
        "ingest" => {
            validate_known_flags(
                args,
                &["--dataset", "-d", "--manifest", "--split-registry"],
                &["--training-only", "--strict"],
            )?;
            let ds = extract_dataset_arg(args)?
                .ok_or(CoreError::Config("tv-train ingest requires --dataset <path>"))?;
            let manifest = extract_opt_str(args, "--manifest")?.map(Path::new);
            let split_registry = extract_opt_str(args, "--split-registry")?.map(Path::new);
            let training_only = has_flag(args, "--training-only");
            let raw = std::fs::read_to_string(ds)
                .map_err(|e| CoreError::IoError(format!("failed to read `{ds}`: {e}")))?;
            let rep = ingest_prx_trajectory_jsonl(&raw, manifest, training_only)?;
            if training_only {
                rep.require_trainable()?;
            }
            if let Some(reg_path) = split_registry {
                let gids: Vec<&str> = rep.accepted.iter().map(|s| s.group_id.as_str()).collect();
                let reg_cnt = rsi_cli_post_train::verify_split_registry_jsonl(reg_path, &gids)?;
                return Ok(format!(
                    "{} split_registry_verified={reg_cnt}",
                    rep.summary_line(ds)
                ));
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
            validate_known_flags(
                args,
                &[
                    "--model",
                    "--dataset",
                    "-d",
                    "--manifest",
                    "--steps",
                    "--total-steps",
                    "--max-seq-len",
                    "--lr",
                    "--seed",
                    "--run-id",
                    "--resume-ckpt",
                    "--save-ckpt",
                    "--backend",
                    "--lora-targets",
                    "--layers",
                    "--out",
                    "--rank",
                    "--alpha",
                    "--artifact-id",
                    "--precision",
                    "--world-size",
                    "--dp-size",
                    "--tp-size",
                    "--cp-size",
                    "--ep-size",
                    "--dist-rank",
                    "--nccl-unique-id",
                ],
                &["--strict", "--grad-checkpoint"],
            )?;
            let (req_be, act_be) = resolve_training_backend(args)?;
            let mesh_cfg = rsi_cuda_ddp::CudaDistributedMeshConfig::parse_cli_with_rank_flag(args, 1, 1, "--dist-rank")?;
            let _ = mesh_cfg.require_dp_only("sft")?;
            let steps = parse_opt_usize_strict(args, "--steps", 2, 1)?;
            let _total_steps = parse_opt_u64_strict(args, "--total-steps", 8)?;
            let max_seq_len = parse_opt_usize_strict(args, "--max-seq-len", 128, 2)?;
            let lr = parse_opt_f64_strict(args, "--lr", 1e-3, Some(0.0))?;
            let seed = parse_opt_u64_strict(args, "--seed", 42)?;
            if let Some(model_path) = extract_opt_str(args, "--model")? {
                let ds = extract_dataset_arg(args)?
                    .ok_or(CoreError::Config("real SFT requires --dataset <prx.jsonl>"))?;
                let manifest = extract_opt_str(args, "--manifest")?.map(Path::new);
                let run_id = extract_opt_str(args, "--run-id")?.unwrap_or("sft-run");
                let resume = extract_opt_str(args, "--resume-ckpt")?.map(Path::new);
                let save = extract_opt_str(args, "--save-ckpt")?.map(Path::new);
                // TV-23: SFT with `--lora-targets` dispatches directly to multi-projection LoRA (`tv-lora-v2`).
                if let Some(lora_targets) = extract_opt_str(args, "--lora-targets")? {
                    let out_dir = extract_opt_str(args, "--out")?.ok_or(CoreError::Config(
                        "SFT --lora-targets requires --out <tv-lora-v2-dir>",
                    ))?;
                    let rank = parse_opt_usize_strict(args, "--rank", 4, 1)?;
                    let alpha = parse_opt_f32_strict(args, "--alpha", 8.0, Some(0.0))?;
                    let artifact_id = extract_opt_str(args, "--artifact-id")?
                        .unwrap_or("sft-lora-cand")
                        .to_string();
                    let scope = MultiLayerLoraScope::parse_cli(
                        extract_opt_str(args, "--layers")?,
                        Some(lora_targets),
                        has_flag(args, "--grad-checkpoint"),
                    )?;
                    let precision = extract_opt_str(args, "--precision")?
                        .unwrap_or("fp32")
                        .to_string();
                    let mcfg = MultiLayerLoraConfig {
                        rank,
                        alpha,
                        steps,
                        max_seq_len,
                        lr,
                        seed,
                        run_id: run_id.to_string(),
                        artifact_id,
                        precision,
                    };
                    if mesh_cfg.world_size >= 2 {
                        if act_be != "cuda" {
                            return Err(CoreError::Unsupported(
                                "multi-GPU --world-size >= 2 SFT-LoRA requires --backend cuda with NCCL",
                            ));
                        }
                        let drep = rsi_cuda_ddp::run_cuda_multi_gpu_lora_ddp(
                            Path::new(model_path),
                            Path::new(ds),
                            manifest,
                            Path::new(out_dir),
                            &mcfg,
                            &scope,
                            &mesh_cfg,
                            resume,
                            save,
                        )?;
                        let mrep = &drep.inner;
                        let rss_str = mrep.host_rss_bytes.map_or_else(|| "unknown".to_string(), |b| b.to_string());
                        let diff_str = drep.max_rank_adapter_diff.map_or_else(|| "unverified".to_string(), |v| format!("{v:.3e}"));
                        return Ok(format!(
                            "tv-train sft: mode=real-sft-lora-ddp schema={} requested_backend={req_be} actual_backend=cuda-nccl-ddp requested_topology={} actual_topology={} world_size={} dp={} cp={} tp={} ep={} ctx_baseline={} max_rank_adapter_diff={diff_str} nccl_allreduce_calls={} precision={} artifact_id={} model={} base_sha256={} bundle_sha256={} targets={} requested_grad_ckpt={} effective_grad_ckpt={} start_step={} steps_executed={} end_step={} supervised_tokens={} trainable_scope=lora_multi forward_dev=cuda bwd_dev=cuda opt_dev=cuda base_weight_bytes={} peak_vram_alloc_bytes={} host_rss_bytes={rss_str} sync_count={} diag_loss_before={:.6} diag_loss_after={:.6}",
                            mrep.schema_version, drep.requested_topology.format_compact(), drep.actual_topology.format_compact(), drep.world_size, drep.actual_topology.dp_size, drep.actual_topology.cp_size, drep.actual_topology.tp_size, drep.actual_topology.ep_size, mesh_cfg.context_baseline_tokens, drep.nccl_allreduce_calls, mrep.precision, mrep.artifact_id, mrep.base_model_id, short_sha(&mrep.base_sha256_after), short_sha(&mrep.bundle_sha256), mrep.target_stats.len(), mrep.requested_grad_ckpt, mrep.effective_grad_ckpt, mrep.start_step, mrep.steps_executed, mrep.end_step, mrep.supervised_tokens, mrep.base_weight_bytes, mrep.peak_vram_alloc_bytes, mrep.cuda_sync_count, mrep.diag_loss_before, mrep.diag_loss_after,
                        ));
                    }
                    let mrep = match act_be {
                        "cuda" => rsi_cuda_lora_multi::run_cuda_multilayer_lora_training_with_scope(
                            Path::new(model_path),
                            Path::new(ds),
                            manifest,
                            Path::new(out_dir),
                            &mcfg,
                            &scope,
                            resume,
                            save,
                        )?,
                        "metal" => {
                            rsi_metal_lora_multi::run_metal_multilayer_lora_training_with_scope(
                                Path::new(model_path),
                                Path::new(ds),
                                manifest,
                                Path::new(out_dir),
                                &mcfg,
                                &scope,
                                resume,
                                save,
                            )?
                        }
                        _ => run_multilayer_lora_training_with_scope(
                            Path::new(model_path),
                            Path::new(ds),
                            manifest,
                            Path::new(out_dir),
                            &mcfg,
                            &scope,
                            resume,
                            save,
                        )?,
                    };
                    let rss_str = mrep
                        .host_rss_bytes
                        .map_or_else(|| "unknown".to_string(), |b| b.to_string());
                    return Ok(format!(
                        "tv-train sft: mode=real-sft-lora schema={} requested_backend={req_be} actual_backend={act_be} precision={} artifact_id={} model={} base_sha256={} bundle_sha256={} targets={} requested_grad_ckpt={} effective_grad_ckpt={} start_step={} steps_executed={} end_step={} supervised_tokens={} trainable_scope=lora_multi forward_dev={act_be} bwd_dev={act_be} opt_dev={act_be} base_weight_bytes={} peak_vram_alloc_bytes={} host_rss_bytes={rss_str} sync_count={} diag_loss_before={:.6} diag_loss_after={:.6}",
                        mrep.schema_version,
                        mrep.precision,
                        mrep.artifact_id,
                        mrep.base_model_id,
                        short_sha(&mrep.base_sha256_after),
                        short_sha(&mrep.bundle_sha256),
                        mrep.target_stats.len(),
                        mrep.requested_grad_ckpt,
                        mrep.effective_grad_ckpt,
                        mrep.start_step,
                        mrep.steps_executed,
                        mrep.end_step,
                        mrep.supervised_tokens,
                        mrep.base_weight_bytes,
                        mrep.peak_vram_alloc_bytes,
                        mrep.cuda_sync_count,
                        mrep.diag_loss_before,
                        mrep.diag_loss_after,
                    ));
                }
                if mesh_cfg.world_size >= 2 {
                    return Err(CoreError::Config(
                        "multi-GPU --world-size >= 2 SFT requires --lora-targets <all|csv> --out <dir> (or use `tv-train ddp`)",
                    ));
                }
                if act_be == "metal" {
                    return Err(CoreError::Unsupported(
                        "lm-head-only SFT on --backend metal is unsupported; pass --lora-targets <all|csv> --out <dir> for native Metal LoRA SFT",
                    ));
                }
                let cfg = RealSftConfig {
                    steps,
                    max_seq_len,
                    lr,
                    seed,
                    run_id: run_id.to_string(),
                };
                let rep = if act_be == "cuda" {
                    rsi_cuda_train::run_cuda_sft_training(
                        Path::new(model_path),
                        Path::new(ds),
                        manifest,
                        &cfg,
                        resume,
                        save,
                    )?
                } else {
                    run_real_model_sft(
                        Path::new(model_path),
                        Path::new(ds),
                        manifest,
                        &cfg,
                        resume,
                        save,
                    )?
                };
                let step_status = if rep.steps_executed == 0 {
                    "zero_new_steps"
                } else {
                    "updated"
                };
                let fwd_dev = if act_be == "cuda" {
                    "cpu_backbone+gpu_head"
                } else {
                    "cpu"
                };
                return Ok(format!(
                    "tv-train sft: mode=real-sft requested_backend={req_be} actual_backend={act_be} step_status={step_status} model={} base_sha256={} accepted={} quarantined={} rejected={} truncated_samples={} truncated_tokens={} zero_sup_skipped={} supervised_tokens={} start_step={} steps_executed={} end_step={} steps={} global_step={} cursor={} trainable_scope=lm_head_only forward_dev={fwd_dev} bwd_dev={act_be} opt_dev={act_be} loss_start={:.6} loss_end={:.6} param_l2_delta={:.6}",
                    rep.model_id,
                    short_sha(&rep.base_sha256),
                    rep.accepted_samples,
                    rep.quarantined_samples,
                    rep.rejected_samples,
                    rep.truncated_samples,
                    rep.truncated_tokens,
                    rep.zero_supervised_skipped,
                    rep.total_supervised_tokens,
                    rep.global_step.saturating_sub(rep.steps_executed as u64),
                    rep.steps_executed,
                    rep.global_step,
                    rep.steps_executed,
                    rep.global_step,
                    rep.sampler_cursor,
                    rep.loss_start,
                    rep.loss_end,
                    rep.param_l2_delta,
                ));
            }
            if mesh_cfg.world_size >= 2 {
                return Err(CoreError::Unsupported(
                    "multi-GPU --world-size >= 2 SFT requires --backend cuda --model <hf-dir> --dataset <prx.jsonl> --lora-targets <all|csv> --out <dir>",
                ));
            }
            if has_flag(args, "--strict") {
                return Err(CoreError::Config(
                    "strict SFT requires --model <hf-dir> and --dataset <prx.jsonl> (refusing micro-regression fallback)",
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
                "tv-train sft: mode=micro-regression requested_backend={req_be} actual_backend={act_be} seq_len={} supervised_assistant_tokens={supervised}",
                inp.len()
            ))
        }
        "dpo" => {
            validate_known_flags(
                args,
                &[
                    "--model",
                    "--dataset",
                    "-d",
                    "--beta",
                    "--steps",
                    "--lr",
                    "--max-seq-len",
                    "--seed",
                    "--run-id",
                    "--resume-ckpt",
                    "--save-ckpt",
                    "--backend",
                    "--lora-targets",
                    "--layers",
                    "--out",
                    "--rank",
                    "--alpha",
                    "--artifact-id",
                    "--precision",
                ],
                &["--demo", "--strict", "--grad-checkpoint"],
            )?;
            let (req_be, act_be) = resolve_training_backend(args)?;
            if has_flag(args, "--demo") {
                if has_flag(args, "--strict") {
                    return Err(CoreError::Config(
                        "strict DPO refuses --demo fixed example",
                    ));
                }
                let out = dpo_loss_and_grads(-1.4, -2.9, -1.8, -2.5, 0.2)?;
                return Ok(format!(
                    "tv-train dpo: mode=demo_unverified requested_backend={req_be} actual_backend={act_be} loss={:.6} reward_margin={:.6}",
                    out.loss, out.implicit_reward_margin
                ));
            }
            let ds = extract_dataset_arg(args)?.ok_or(CoreError::Config(
                "tv-train dpo requires --dataset <pairs.jsonl> (or explicit --demo for unverified math example)",
            ))?;
            let ds_path = Path::new(ds);
            if !ds_path.is_file() {
                return Err(CoreError::IoError(format!(
                    "DPO dataset file not found: {ds}"
                )));
            }
            let model_path = extract_opt_str(args, "--model")?.ok_or(CoreError::Config(
                "real DPO training requires --model <hf-dir> alongside --dataset <pairs.jsonl>",
            ))?;
            let resume_ckpt = extract_opt_str(args, "--resume-ckpt")?.map(Path::new);
            let save_ckpt = extract_opt_str(args, "--save-ckpt")?.map(Path::new);
            // TV-23: DPO with `--lora-targets` trains multi-projection LoRA (`tv-lora-v2`) with frozen reference!
            if let Some(lora_targets) = extract_opt_str(args, "--lora-targets")? {
                if act_be != "cpu" {
                    return Err(CoreError::Unsupported(
                        "multi-projection DPO-LoRA currently supports --backend cpu (no silent fallback)",
                    ));
                }
                let out_dir = extract_opt_str(args, "--out")?.ok_or(CoreError::Config(
                    "DPO --lora-targets requires --out <tv-lora-v2-dir>",
                ))?;
                let scope = MultiLayerLoraScope::parse_cli(
                    extract_opt_str(args, "--layers")?,
                    Some(lora_targets),
                    has_flag(args, "--grad-checkpoint"),
                )?;
                let dcfg = rsi_dpo_lora::RealDpoLoraConfig {
                    beta: parse_opt_f64_strict(args, "--beta", 0.1, Some(0.0))?,
                    rank: parse_opt_usize_strict(args, "--rank", 4, 1)?,
                    alpha: parse_opt_f32_strict(args, "--alpha", 8.0, Some(0.0))?,
                    steps: parse_opt_usize_strict(args, "--steps", 4, 1)?,
                    lr: parse_opt_f64_strict(args, "--lr", 1e-3, Some(0.0))?,
                    max_seq_len: parse_opt_usize_strict(args, "--max-seq-len", 128, 2)?,
                    seed: parse_opt_u64_strict(args, "--seed", 42)?,
                    run_id: extract_opt_str(args, "--run-id")?
                        .unwrap_or("dpo-lora-run")
                        .to_string(),
                    artifact_id: extract_opt_str(args, "--artifact-id")?
                        .unwrap_or("dpo-lora-cand")
                        .to_string(),
                };
                let rep = rsi_dpo_lora::run_real_dpo_lora_training(
                    Path::new(model_path),
                    ds_path,
                    Path::new(out_dir),
                    &dcfg,
                    &scope,
                    resume_ckpt,
                    save_ckpt,
                )?;
                return Ok(format!(
                    "tv-train dpo: mode=real-dpo-lora schema={} requested_backend={req_be} actual_backend={act_be} artifact_id={} model={} base_sha256={} bundle_sha256={} ref_frozen={} targets={} pairs={} start_step={} steps_executed={} end_step={} loss_init={:.6} loss_final={:.6} margin_before={:.6} margin_after={:.6} param_l2_delta={:.6}",
                    rep.schema_version,
                    rep.artifact_id,
                    rep.model_id,
                    short_sha(&rep.base_sha256_after),
                    short_sha(&rep.bundle_sha256),
                    rep.base_sha256_before == rep.base_sha256_after,
                    rep.target_stats.len(),
                    rep.pairs_used,
                    rep.start_step,
                    rep.steps_executed,
                    rep.end_step,
                    rep.loss_init,
                    rep.loss_final,
                    rep.mean_margin_before,
                    rep.mean_margin_after,
                    rep.param_l2_delta,
                ));
            }
            if act_be == "metal" {
                return Err(CoreError::Unsupported(
                    "lm-head-only DPO on --backend metal is unsupported (no silent CPU fallback)",
                ));
            }
            let cfg = RealDpoConfig {
                beta: parse_opt_f64_strict(args, "--beta", 0.1, Some(0.0))?,
                steps: parse_opt_usize_strict(args, "--steps", 4, 1)?,
                lr: parse_opt_f64_strict(args, "--lr", 1e-3, Some(0.0))?,
                max_seq_len: parse_opt_usize_strict(args, "--max-seq-len", 128, 2)?,
                seed: parse_opt_u64_strict(args, "--seed", 42)?,
                run_id: extract_opt_str(args, "--run-id")?
                    .unwrap_or("dpo-run")
                    .to_string(),
            };
            let rep = if act_be == "cuda" {
                rsi_cuda_train::run_cuda_dpo_training(
                    Path::new(model_path),
                    ds_path,
                    &cfg,
                    resume_ckpt,
                    save_ckpt,
                )?
            } else {
                run_real_dpo_training_with_ckpt(
                    Path::new(model_path),
                    ds_path,
                    &cfg,
                    resume_ckpt,
                    save_ckpt,
                )?
            };
            Ok(format!(
                "tv-train dpo: mode=real-dpo requested_backend={req_be} actual_backend={act_be} model={} base_sha256={} ref_frozen={} pairs={} steps={} loss_init={:.6} loss_final={:.6} margin_before={:.6} margin_after={:.6} param_l2_delta={:.6}",
                rep.model_id,
                short_sha(&rep.base_sha256),
                rep.reference_sha256_before == rep.reference_sha256_after,
                rep.pairs_used,
                rep.steps_executed,
                rep.loss_init,
                rep.loss_final,
                rep.mean_margin_before,
                rep.mean_margin_after,
                rep.param_l2_delta,
            ))
        }
        "lora" => {
            validate_known_flags(
                args,
                &[
                    "--model",
                    "--dataset",
                    "-d",
                    "--manifest",
                    "--out",
                    "--target-layer",
                    "--layers",
                    "--targets",
                    "--rank",
                    "--alpha",
                    "--steps",
                    "--max-seq-len",
                    "--lr",
                    "--seed",
                    "--run-id",
                    "--artifact-id",
                    "--resume-ckpt",
                    "--save-ckpt",
                    "--backend",
                    "--precision",
                    "--world-size",
                    "--dp-size",
                    "--tp-size",
                    "--cp-size",
                    "--ep-size",
                    "--dist-rank",
                    "--nccl-unique-id",
                ],
                &["--strict", "--grad-checkpoint"],
            )?;
            let (req_be, act_be) = resolve_training_backend(args)?;
            let mesh_cfg = rsi_cuda_ddp::CudaDistributedMeshConfig::parse_cli_with_rank_flag(args, 1, 1, "--dist-rank")?;
            let _ = mesh_cfg.require_dp_only("lora")?;
            let rank = parse_opt_usize_strict(args, "--rank", 4, 1)?;
            let alpha = parse_opt_f32_strict(args, "--alpha", 8.0, Some(0.0))?;
            let steps = parse_opt_usize_strict(args, "--steps", 6, 1)?;
            let max_seq_len = parse_opt_usize_strict(args, "--max-seq-len", 128, 2)?;
            let lr = parse_opt_f64_strict(args, "--lr", 5e-3, Some(0.0))?;
            let seed = parse_opt_u64_strict(args, "--seed", 42)?;
            if let Some(model_path) = extract_opt_str(args, "--model")? {
                let ds = extract_dataset_arg(args)?
                    .ok_or(CoreError::Config("real LoRA requires --dataset <prx.jsonl>"))?;
                let out_dir = extract_opt_str(args, "--out")?
                    .ok_or(CoreError::Config("real LoRA requires --out <adapter-dir>"))?;
                let manifest = extract_opt_str(args, "--manifest")?.map(Path::new);
                let resume_ckpt = extract_opt_str(args, "--resume-ckpt")?.map(Path::new);
                let save_ckpt = extract_opt_str(args, "--save-ckpt")?.map(Path::new);
                let target_layer = extract_opt_str(args, "--target-layer")?
                    .unwrap_or("lm_head")
                    .to_string();
                let run_id = extract_opt_str(args, "--run-id")?
                    .unwrap_or("lora-run")
                    .to_string();
                let artifact_id = extract_opt_str(args, "--artifact-id")?
                    .unwrap_or("lora-cand-1")
                    .to_string();
                if target_layer == "multi" {
                    let scope = MultiLayerLoraScope::parse_cli(
                        extract_opt_str(args, "--layers")?,
                        extract_opt_str(args, "--targets")?,
                        has_flag(args, "--grad-checkpoint"),
                    )?;
                    let precision = extract_opt_str(args, "--precision")?
                        .unwrap_or("fp32")
                        .to_string();
                    let mcfg = MultiLayerLoraConfig {
                        rank,
                        alpha,
                        steps,
                        max_seq_len,
                        lr,
                        seed,
                        run_id,
                        artifact_id,
                        precision,
                    };
                    if mesh_cfg.world_size >= 2 {
                        if act_be != "cuda" {
                            return Err(CoreError::Unsupported(
                                "multi-GPU --world-size >= 2 LoRA requires --backend cuda with NCCL",
                            ));
                        }
                        let drep = rsi_cuda_ddp::run_cuda_multi_gpu_lora_ddp(
                            Path::new(model_path),
                            Path::new(ds),
                            manifest,
                            Path::new(out_dir),
                            &mcfg,
                            &scope,
                            &mesh_cfg,
                            resume_ckpt,
                            save_ckpt,
                        )?;
                        let mrep = &drep.inner;
                        let rss_str = mrep.host_rss_bytes.map_or_else(|| "unknown".to_string(), |b| b.to_string());
                        let diff_str = drep.max_rank_adapter_diff.map_or_else(|| "unverified".to_string(), |v| format!("{v:.3e}"));
                        return Ok(format!(
                            "tv-train lora: mode=real-lora-multi-ddp schema={} requested_backend={req_be} actual_backend=cuda-nccl-ddp requested_topology={} actual_topology={} world_size={} dp={} cp={} tp={} ep={} ctx_baseline={} max_rank_adapter_diff={diff_str} nccl_allreduce_calls={} precision={} artifact_id={} base_model={} base_sha256={} bundle_sha256={} targets={} requested_grad_ckpt={} effective_grad_ckpt={} grad_ckpt={} start_step={} steps_executed={} end_step={} steps={} supervised_tokens={} trainable_scope=lora_multi forward_dev=cuda bwd_dev=cuda opt_dev=cuda base_weight_bytes={} attn_workspace_bytes={} ce_chunk_tokens={} peak_vram_alloc_bytes={} host_rss_bytes={rss_str} cuda_sync_count={} step_ms={:.2} tok_per_s={:.1} diag_loss_before={:.6} diag_loss_after={:.6}",
                            mrep.schema_version, drep.requested_topology.format_compact(), drep.actual_topology.format_compact(), drep.world_size, drep.actual_topology.dp_size, drep.actual_topology.cp_size, drep.actual_topology.tp_size, drep.actual_topology.ep_size, mesh_cfg.context_baseline_tokens, drep.nccl_allreduce_calls, mrep.precision, mrep.artifact_id, mrep.base_model_id, short_sha(&mrep.base_sha256_after), short_sha(&mrep.bundle_sha256), mrep.target_stats.len(), mrep.requested_grad_ckpt, mrep.effective_grad_ckpt, mrep.effective_grad_ckpt, mrep.start_step, mrep.steps_executed, mrep.end_step, mrep.steps_executed, mrep.supervised_tokens, mrep.base_weight_bytes, mrep.attn_workspace_bytes, mrep.ce_chunk_tokens, mrep.peak_vram_alloc_bytes, mrep.cuda_sync_count, mrep.step_ms, mrep.tok_per_s, mrep.diag_loss_before, mrep.diag_loss_after,
                        ));
                    }
                    let mrep = match act_be {
                        "cuda" => rsi_cuda_lora_multi::run_cuda_multilayer_lora_training_with_scope(
                            Path::new(model_path),
                            Path::new(ds),
                            manifest,
                            Path::new(out_dir),
                            &mcfg,
                            &scope,
                            resume_ckpt,
                            save_ckpt,
                        )?,
                        "metal" => {
                            rsi_metal_lora_multi::run_metal_multilayer_lora_training_with_scope(
                                Path::new(model_path),
                                Path::new(ds),
                                manifest,
                                Path::new(out_dir),
                                &mcfg,
                                &scope,
                                resume_ckpt,
                                save_ckpt,
                            )?
                        }
                        _ => run_multilayer_lora_training_with_scope(
                            Path::new(model_path),
                            Path::new(ds),
                            manifest,
                            Path::new(out_dir),
                            &mcfg,
                            &scope,
                            resume_ckpt,
                            save_ckpt,
                        )?,
                    };
                    let rss_str = mrep
                        .host_rss_bytes
                        .map_or_else(|| "unknown".to_string(), |b| b.to_string());
                    return Ok(format!(
                        "tv-train lora: mode=real-lora-multi schema={} requested_backend={req_be} actual_backend={act_be} precision={} artifact_id={} base_model={} base_sha256={} bundle_sha256={} targets={} requested_grad_ckpt={} effective_grad_ckpt={} grad_ckpt={} start_step={} steps_executed={} end_step={} steps={} supervised_tokens={} trainable_scope=lora_multi forward_dev={act_be} bwd_dev={act_be} opt_dev={act_be} base_weight_bytes={} attn_workspace_bytes={} ce_chunk_tokens={} peak_vram_alloc_bytes={} host_rss_bytes={rss_str} cuda_sync_count={} step_ms={:.2} tok_per_s={:.1} diag_loss_before={:.6} diag_loss_after={:.6}",
                        mrep.schema_version,
                        mrep.precision,
                        mrep.artifact_id,
                        mrep.base_model_id,
                        short_sha(&mrep.base_sha256_after),
                        short_sha(&mrep.bundle_sha256),
                        mrep.target_stats.len(),
                        mrep.requested_grad_ckpt,
                        mrep.effective_grad_ckpt,
                        mrep.effective_grad_ckpt,
                        mrep.start_step,
                        mrep.steps_executed,
                        mrep.end_step,
                        mrep.steps_executed,
                        mrep.supervised_tokens,
                        mrep.base_weight_bytes,
                        mrep.attn_workspace_bytes,
                        mrep.ce_chunk_tokens,
                        mrep.peak_vram_alloc_bytes,
                        mrep.cuda_sync_count,
                        mrep.step_ms,
                        mrep.tok_per_s,
                        mrep.diag_loss_before,
                        mrep.diag_loss_after,
                    ));
                }
                if mesh_cfg.world_size >= 2 {
                    return Err(CoreError::Config(
                        "multi-GPU --world-size >= 2 LoRA requires --target-layer multi",
                    ));
                }
                let cfg = RealLoraConfig {
                    target_layer,
                    rank,
                    alpha,
                    steps,
                    max_seq_len,
                    lr,
                    seed,
                    run_id,
                    artifact_id,
                };
                let rep = if act_be == "cuda" {
                    rsi_cuda_lora::run_cuda_single_lora_training(
                        Path::new(model_path),
                        Path::new(ds),
                        manifest,
                        Path::new(out_dir),
                        &cfg,
                        resume_ckpt,
                        save_ckpt,
                    )?
                } else if act_be == "metal" {
                    return Err(CoreError::Unsupported(
                        "single-layer LoRA on --backend metal requires --target-layer multi (use --layers last-1 --targets o_proj for single-layer Metal LoRA)",
                    ));
                } else {
                    run_real_lora_training_with_ckpt(
                        Path::new(model_path),
                        Path::new(ds),
                        manifest,
                        Path::new(out_dir),
                        &cfg,
                        resume_ckpt,
                        save_ckpt,
                    )?
                };
                return Ok(format!(
                    "tv-train lora: mode=real-lora requested_backend={req_be} actual_backend={act_be} artifact_id={} base_model={} base_sha256={} adapter_sha256={} target_layer={} rank={} steps={} supervised_tokens={} loss_start={:.6} loss_end={:.6} lora_a_delta={:.6} lora_b_delta={:.6}",
                    rep.artifact_id,
                    rep.base_model_id,
                    short_sha(&rep.base_sha256_after),
                    short_sha(&rep.adapter_sha256),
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
            if mesh_cfg.world_size >= 2 {
                return Err(CoreError::Unsupported(
                    "multi-GPU --world-size >= 2 LoRA requires --backend cuda --model <hf-dir> --dataset <prx.jsonl> --target-layer multi --out <dir>",
                ));
            }
            if has_flag(args, "--strict") {
                return Err(CoreError::Config(
                    "strict LoRA requires --model <hf-dir>, --dataset <prx.jsonl>, and --out <dir> (refusing micro-demo fallback)",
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
                "tv-train lora: mode=micro-demo requested_backend={req_be} actual_backend={act_be} rank={} d_b_len={}",
                br.rank,
                grads.d_lora_b.len()
            ))
        }
        "qlora" => {
            validate_known_flags(
                args,
                &[
                    "--model",
                    "--dataset",
                    "-d",
                    "--manifest",
                    "--out",
                    "--layers",
                    "--targets",
                    "--rank",
                    "--alpha",
                    "--steps",
                    "--max-seq-len",
                    "--lr",
                    "--seed",
                    "--run-id",
                    "--artifact-id",
                    "--resume-ckpt",
                    "--save-ckpt",
                    "--backend",
                    "--precision",
                ],
                &["--strict", "--demo", "--grad-checkpoint"],
            )?;
            let (req_be, act_be) = resolve_training_backend(args)?;
            if let Some(model_path) = extract_opt_str(args, "--model")? {
                let ds = extract_dataset_arg(args)?
                    .ok_or(CoreError::Config("real QLoRA requires --dataset <prx.jsonl>"))?;
                let out_dir = extract_opt_str(args, "--out")?
                    .ok_or(CoreError::Config("real QLoRA requires --out <adapter-dir>"))?;
                let manifest = extract_opt_str(args, "--manifest")?.map(Path::new);
                let resume_ckpt = extract_opt_str(args, "--resume-ckpt")?.map(Path::new);
                let save_ckpt = extract_opt_str(args, "--save-ckpt")?.map(Path::new);
                let scope = MultiLayerLoraScope::parse_cli(
                    extract_opt_str(args, "--layers")?,
                    extract_opt_str(args, "--targets")?,
                    has_flag(args, "--grad-checkpoint"),
                )?;
                let qcfg = MultiLayerLoraConfig {
                    rank: parse_opt_usize_strict(args, "--rank", 4, 1)?,
                    alpha: parse_opt_f32_strict(args, "--alpha", 8.0, Some(0.0))?,
                    steps: parse_opt_usize_strict(args, "--steps", 4, 1)?,
                    max_seq_len: parse_opt_usize_strict(args, "--max-seq-len", 128, 2)?,
                    lr: parse_opt_f64_strict(args, "--lr", 5e-3, Some(0.0))?,
                    seed: parse_opt_u64_strict(args, "--seed", 42)?,
                    run_id: extract_opt_str(args, "--run-id")?
                        .unwrap_or("qlora-run")
                        .to_string(),
                    artifact_id: extract_opt_str(args, "--artifact-id")?
                        .unwrap_or("qlora-nf4-cand")
                        .to_string(),
                    precision: "nf4".to_string(),
                };
                if act_be == "cuda" || act_be == "metal" {
                    let mrep = if act_be == "cuda" {
                        rsi_cuda_lora_multi::run_cuda_multilayer_lora_training_with_scope(
                            Path::new(model_path),
                            Path::new(ds),
                            manifest,
                            Path::new(out_dir),
                            &qcfg,
                            &scope,
                            resume_ckpt,
                            save_ckpt,
                        )?
                    } else {
                        rsi_metal_lora_multi::run_metal_multilayer_lora_training_with_scope(
                            Path::new(model_path),
                            Path::new(ds),
                            manifest,
                            Path::new(out_dir),
                            &qcfg,
                            &scope,
                            resume_ckpt,
                            save_ckpt,
                        )?
                    };
                    let comp = if mrep.base_weight_bytes > 0 {
                        mrep.fp32_equiv_base_bytes as f64 / mrep.base_weight_bytes as f64
                    } else {
                        1.0
                    };
                    let rss_str = mrep
                        .host_rss_bytes
                        .map_or_else(|| "unknown".to_string(), |b| b.to_string());
                    return Ok(format!(
                        "tv-train qlora: mode=real-qlora-nf4-gpu schema={} requested_backend={req_be} actual_backend={act_be} precision=nf4 artifact_id={} base_model={} base_sha256={} bundle_sha256={} nf4_base_bytes={} fp32_equiv_bytes={} compression_ratio={comp:.2}x targets={} requested_grad_ckpt={} effective_grad_ckpt={} start_step={} steps_executed={} end_step={} supervised_tokens={} forward_dev={act_be} bwd_dev={act_be} opt_dev={act_be} peak_vram_alloc_bytes={} host_rss_bytes={rss_str} step_ms={:.2} tok_per_s={:.1} diag_loss_before={:.6} diag_loss_after={:.6}",
                        mrep.schema_version,
                        mrep.artifact_id,
                        mrep.base_model_id,
                        short_sha(&mrep.base_sha256_after),
                        short_sha(&mrep.bundle_sha256),
                        mrep.base_weight_bytes,
                        mrep.fp32_equiv_base_bytes,
                        mrep.target_stats.len(),
                        mrep.requested_grad_ckpt,
                        mrep.effective_grad_ckpt,
                        mrep.start_step,
                        mrep.steps_executed,
                        mrep.end_step,
                        mrep.supervised_tokens,
                        mrep.peak_vram_alloc_bytes,
                        mrep.step_ms,
                        mrep.tok_per_s,
                        mrep.diag_loss_before,
                        mrep.diag_loss_after,
                    ));
                }
                let rep = rsi_qlora::run_real_qlora_training(
                    Path::new(model_path),
                    Path::new(ds),
                    manifest,
                    Path::new(out_dir),
                    &qcfg,
                    &scope,
                    resume_ckpt,
                    save_ckpt,
                )?;
                let rss_str = rep
                    .host_rss_bytes
                    .map_or_else(|| "unknown".to_string(), |b| b.to_string());
                return Ok(format!(
                    "tv-train qlora: mode=real-qlora-nf4 schema={} requested_backend={req_be} actual_backend={act_be} artifact_id={} base_model={} base_sha256={} bundle_sha256={} quantized_layers={} nf4_base_bytes={} fp32_equiv_bytes={} compression_ratio={:.2}x targets={} start_step={} steps_executed={} end_step={} supervised_tokens={} host_rss_bytes={rss_str} diag_loss_before={:.6} diag_loss_after={:.6}",
                    rep.schema_version,
                    rep.artifact_id,
                    rep.base_model_id,
                    short_sha(&rep.base_sha256_after),
                    short_sha(&rep.bundle_sha256),
                    rep.quantized_layers,
                    rep.nf4_base_bytes,
                    rep.fp32_equiv_bytes,
                    rep.compression_ratio,
                    rep.target_stats.len(),
                    rep.start_step,
                    rep.steps_executed,
                    rep.end_step,
                    rep.supervised_tokens,
                    rep.diag_loss_before,
                    rep.diag_loss_after,
                ));
            }
            if has_flag(args, "--strict") || req_be != "cpu" {
                return Err(CoreError::Config(
                    "strict QLoRA requires --model <hf-dir>, --dataset <prx.jsonl>, and --out <dir> on --backend cpu",
                ));
            }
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
                "tv-train qlora: mode=demo_unverified actual_backend=cpu nf4_bytes={} dx_len={}",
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
            validate_known_flags(
                args,
                &[
                    "--dataset",
                    "-d",
                    "--task",
                    "--model",
                    "--adapter",
                    "--fpr-gate",
                    "--max-new-tokens",
                    "--out",
                    "--outcomes-out",
                ],
                &["--strict", "--demo-fpr"],
            )?;
            if let Some(ds) = extract_dataset_arg(args)? {
                let task = extract_opt_str(args, "--task")?.unwrap_or("classification");
                let model = extract_opt_str(args, "--model")?.map(Path::new);
                let adapter = extract_opt_str(args, "--adapter")?.map(Path::new);
                let out_json = extract_opt_str(args, "--out")?.map(Path::new);
                let outcomes_out = extract_opt_str(args, "--outcomes-out")?.map(Path::new);
                return match task {
                    "classification" => {
                        let fpr_gate = parse_opt_f64_strict(args, "--fpr-gate", 0.001, Some(0.0))?;
                        let rep = run_real_classification_eval_with_adapter(
                            Path::new(ds),
                            model,
                            adapter,
                            fpr_gate,
                        )?;
                        if let Some(p) = out_json {
                            write_classification_eval_json(&rep, p)?;
                        }
                        if let Some(p) = outcomes_out {
                            write_eval_outcomes_jsonl(&rep.per_sample, p)?;
                        }
                        Ok(format!(
                            "tv-train eval: task=classification eval_mode={} total={} benign_n={} threat_n={} fp={} tp={} upper95_fpr={:.6} fpr_gate={:.6} meets_gate={}",
                            rep.eval_mode,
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
                        let max_new = parse_opt_usize_strict(args, "--max-new-tokens", 16, 1)?;
                        let rep = run_real_generation_eval(Path::new(ds), m, adapter, max_new)?;
                        if let Some(p) = out_json {
                            write_generation_eval_json(&rep, p)?;
                        }
                        if let Some(p) = outcomes_out {
                            write_eval_outcomes_jsonl(&rep.per_sample, p)?;
                        }
                        Ok(format!(
                            "tv-train eval: task=generation total={} supervised_tokens={} val_loss={:.6} ppl={:.4} exact_matches={} prefix_matches={} budget={} task_score={:.4}",
                            rep.total_samples,
                            rep.supervised_tokens,
                            rep.mean_val_loss,
                            rep.perplexity,
                            rep.exact_matches,
                            rep.prefix_matches,
                            rep.max_new_tokens_budget,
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
            let cand_opt = extract_opt_str(args, "--candidate")?
                .or(extract_opt_str(args, "--ckpt")?)
                .or(extract_opt_str(args, "--adapter")?);
            if let Some(cand) = cand_opt {
                let out_dir = extract_opt_str(args, "--out")?
                    .ok_or(CoreError::Config("tv-train export --candidate requires --out <dir>"))?;
                let base_model = extract_opt_str(args, "--base-model")?
                    .or(extract_opt_str(args, "--model")?)
                    .map(Path::new);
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
                    short_sha(&rep.parent_base_sha256),
                    short_sha(&rep.candidate_sha256),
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
            let art_opt = extract_opt_str(args, "--artifact")?
                .or(extract_opt_str(args, "--candidate")?)
                .or(extract_opt_str(args, "--adapter")?);
            if let Some(art) = art_opt {
                let base_model = extract_opt_str(args, "--base-model")?
                    .or(extract_opt_str(args, "--model")?)
                    .map(Path::new);
                let ref_cand = extract_opt_str(args, "--reference-candidate")?.map(Path::new);
                let rep = verify_exported_candidate(Path::new(art), base_model, ref_cand)?;
                return Ok(format!(
                    "tv-train verify: mode=candidate verified=true artifact_id={} kind={} candidate_sha256={} max_abs_diff={:.8} tolerance={} probe_exact={}",
                    rep.artifact_id,
                    rep.artifact_kind,
                    short_sha(&rep.candidate_sha256),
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
        "capabilities" => {
            if has_flag(args, "--json") {
                return Ok(capabilities_manifest::render_capabilities_manifest_json());
            }
            let cuda_compiled = cfg!(feature = "cuda");
            let cuda_live = rsi_cuda_lora::is_live_cuda_training_ready();
            let cuda_sm = rsi_cuda_lora::live_cuda_sm_tag().unwrap_or_else(|| "none".to_string());
            let (cuda_drv_ok, cuda_gpu_count, nccl_live) = rsi_cuda_ddp::probe_live_cuda_nccl_status();
            let cuda_multi_gpu_ddp_ready = cuda_compiled && cuda_live && cuda_drv_ok && cuda_gpu_count >= 2 && nccl_live;
            let metal_compiled = cfg!(feature = "metal");
            let metal_live = rsi_metal_lora_multi::ensure_live_metal_training_available().is_ok();
            Ok(format!(
                "tv-train capabilities: cpu_train=verified cuda_feature_compiled={cuda_compiled} cuda_backward_live_gpu={cuda_live} cuda_live_sm={cuda_sm} cuda_gpu_count={cuda_gpu_count} nccl_runtime_live={nccl_live} cuda_multi_gpu_ddp_ready={cuda_multi_gpu_ddp_ready} context_baseline={} cuda_min_precision=fp32 cuda_wired_targets=sft,dpo,grpo,rm,prm,ppo,ddp:nccl,lora:lm_head,lora:gqa_blocks.last.o_proj,lora:multi(all-layers,all-7-projs,grad-ckpt,nccl-ddp),sft:lora-multi-nccl-ddp,modular:nccl m4_trainers=ddp,inkling,moe metal_feature_compiled={metal_compiled} metal_backward_live_gpu={metal_live} metal_wired_targets=lora:multi(all-layers,all-7-projs,grad-ckpt),sft:lora qlora_nf4=cpu_verified gguf_lora_train=unsupported formats=tv-lora-v1,tv-lora-v2,tv-head-v1,TVCKPT17",
                rsi_cuda_ddp::DEFAULT_CONTEXT_BASELINE_TOKENS,
            ))
        }
        "recover" => recover_cli::run_recover_cli(args),
        "handoff" => recover_cli::run_handoff_cli(args),
        "modular" => modular_cli::run_modular_cli(args),
        "review-stats" => evidence_b01_b10::run_review_stats_cli(args),
        "--help" | "-h" | "help" => Ok(concat!(
            "tv-train (Tensvode ",
            env!("CARGO_PKG_VERSION"),
            ") -- subcommands: capabilities | smoke | ingest | train | sft | dpo | lora | qlora | distill | prune | recover | handoff | modular | review-stats | eval | pair | bootstrap | release-approve | export | verify | score | rft | grpo | rm | prm | ppo | ddp | inkling | moe | help"
        )
        .to_string()),
        other => {
            if let Some(out) = rsi_cli_post_train::try_execute_v21_subcommand(other, args)? {
                return Ok(out);
            }
            Err(CoreError::Config(
                "unknown tv-train subcommand; run `tv-train help`",
            ))
        }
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
#[path = "pt_v21_tests.rs"]
mod pt_v21_tests;

#[cfg(test)]
#[path = "pt_v21_batch_tests.rs"]
mod pt_v21_batch_tests;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
#[path = "audit_v20_tests.rs"]
mod audit_v20_tests;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn tv_train_cli_executes_all_ten_training_distillation_and_export_subcommands() {
        for cmd in [
            "capabilities",
            "smoke",
            "sft",
            "lora",
            "qlora",
            "distill",
            "prune",
            "eval",
            "verify",
            "help",
        ] {
            let out = execute_tv_train_args(&["tv-train".to_string(), cmd.to_string()]).unwrap();
            assert!(!out.is_empty(), "empty output for {cmd}");
        }
        let dpo_demo = execute_tv_train_args(&[
            "tv-train".to_string(),
            "dpo".to_string(),
            "--demo".to_string(),
        ])
        .unwrap();
        assert!(dpo_demo.contains("mode=demo_unverified"));
        assert!(execute_tv_train_args(&["tv-train".to_string(), "dpo".to_string()]).is_err());
        assert!(execute_tv_train_args(&["tv-train".to_string(), "bogus".to_string()]).is_err());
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

    #[test]
    fn tv_train_cli_ddp_nccl_multi_gpu_mesh_and_capabilities_honesty() {
        let cap = execute_tv_train_args(&["tv-train".into(), "capabilities".into()]).unwrap();
        assert!(cap.contains("cuda_gpu_count="), "{cap}");
        assert!(cap.contains("nccl_runtime_live="), "{cap}");
        assert!(cap.contains("cuda_multi_gpu_ddp_ready="), "{cap}");
        assert!(cap.contains("context_baseline=1048576"), "{cap}");
        assert!(cap.contains("ddp:nccl"), "{cap}");
        assert!(cap.contains("modular:nccl"), "{cap}");

        // TV-28: Valid pure DP (`--dp-size 2`, tp=1, cp=1, ep=1) reports exact requested == actual!
        let ddp_cpu = execute_tv_train_args(&[
            "tv-train".into(),
            "ddp".into(),
            "--demo".into(),
            "--backend".into(),
            "cpu".into(),
            "--world-size".into(),
            "2".into(),
            "--dp-size".into(),
            "2".into(),
            "--steps".into(),
            "2".into(),
        ])
        .unwrap();
        assert!(ddp_cpu.contains("world_size=2"), "{ddp_cpu}");
        assert!(ddp_cpu.contains("dp=2 cp=1 tp=1 ep=1"), "{ddp_cpu}");
        assert!(
            ddp_cpu.contains("requested_topology=world=2,dp=2,cp=1,tp=1,ep=1 actual_topology=world=2,dp=2,cp=1,tp=1,ep=1"),
            "{ddp_cpu}"
        );
        assert!(ddp_cpu.contains("ctx_baseline=1048576"), "{ddp_cpu}");
        assert!(ddp_cpu.contains("max_rank_diff=0.000e0"), "{ddp_cpu}");

        // TV-28: Requesting --tp-size 2, --cp-size 2, or --ep-size 2 on ddp / lora / sft MUST fail closed!
        for flag in ["--tp-size", "--cp-size", "--ep-size"] {
            for sub in ["ddp", "lora", "sft"] {
                let mut cmd = vec!["tv-train".into(), sub.into()];
                if sub == "ddp" {
                    cmd.push("--demo".into());
                }
                cmd.extend([
                    "--backend".into(),
                    "cpu".into(),
                    "--world-size".into(),
                    "2".into(),
                    flag.into(),
                    "2".into(),
                ]);
                let res = execute_tv_train_args(&cmd);
                assert!(
                    matches!(res, Err(CoreError::Unsupported(_))),
                    "{sub} {flag}=2 must fail closed: {res:?}"
                );
            }
        }

        // Invalid 3D mesh product MUST fail closed.
        let bad_mesh = execute_tv_train_args(&[
            "tv-train".into(),
            "ddp".into(),
            "--demo".into(),
            "--backend".into(),
            "cpu".into(),
            "--world-size".into(),
            "4".into(),
            "--dp-size".into(),
            "2".into(),
            "--tp-size".into(),
            "1".into(),
        ]);
        assert!(
            bad_mesh.is_err(),
            "expected invalid 3D mesh error: {bad_mesh:?}"
        );

        // CUDA multi-GPU DDP MUST fail closed without --features cuda or live GPUs/NCCL.
        let ddp_cuda = execute_tv_train_args(&[
            "tv-train".into(),
            "ddp".into(),
            "--demo".into(),
            "--backend".into(),
            "cuda".into(),
            "--world-size".into(),
            "2".into(),
        ]);
        assert!(
            matches!(ddp_cuda, Err(CoreError::Unsupported(_))),
            "expected fail-closed CUDA error: {ddp_cuda:?}"
        );

        // Multi-GPU LoRA on CPU or without CUDA binary MUST fail closed (never silently single-rank).
        let lora_cpu_2 = execute_tv_train_args(&[
            "tv-train".into(),
            "lora".into(),
            "--backend".into(),
            "cpu".into(),
            "--world-size".into(),
            "2".into(),
            "--rank".into(),
            "4".into(),
            "--dist-rank".into(),
            "0".into(),
        ]);
        assert!(
            matches!(lora_cpu_2, Err(CoreError::Unsupported(_))),
            "expected fail-closed multi-GPU LoRA error: {lora_cpu_2:?}"
        );
    }
}
