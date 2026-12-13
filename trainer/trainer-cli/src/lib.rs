//! `tensvode-trainer-cli` — Unified `tv-train` command-line entrypoint (`smoke | train | sft | dpo |
//! lora | qlora | distill | prune | eval | export | verify`) and sole architectural adapter bridging
//! `engine-sdk::EvalInspectionApi` to `distillation-core::TeacherPredictor`.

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
use tensvode_trainer_config::TrainerConfig;
use tensvode_trainer_eval::evaluate_fpr_clopper_pearson_95;
use tensvode_trainer_loop::HybridTrainerDriver;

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

fn extract_dataset_arg(args: &[String]) -> CoreResult<Option<&str>> {
    let mut i = 2_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--dataset" | "-d" => {
                let path = args
                    .get(i + 1)
                    .map(String::as_str)
                    .ok_or(CoreError::Config("missing file path after --dataset"))?;
                return Ok(Some(path));
            }
            flag if flag.starts_with("--dataset=") => {
                let path = &flag["--dataset=".len()..];
                if path.is_empty() {
                    return Err(CoreError::Config("empty file path in --dataset="));
                }
                return Ok(Some(path));
            }
            arg if !arg.starts_with('-') => {
                return Ok(Some(arg));
            }
            _ => {
                i += 1;
            }
        }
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
    let total_steps = (batches.len() * epochs).max(8) as u64;
    let cfg = TrainerConfig {
        total_steps,
        warmup_steps: 1,
        peak_lr: 3e-2,
        min_lr: 3e-3,
        ..TrainerConfig::default()
    };
    let mut driver = HybridTrainerDriver::new(cfg, vocab_size, hidden_dim, 0);
    let mut initial_loss = 0.0_f64;
    let mut final_loss = 0.0_f64;
    let mut steps_executed = 0_usize;

    for epoch in 0..epochs {
        let mut epoch_loss_sum = 0.0_f64;
        for (inp, tgts) in &batches {
            let rec = driver.run_step(inp, tgts, &SingleProcessComm)?;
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

    if sft_mode {
        Ok(format!(
            "tv-train {subcmd}: dataset={dataset_path} samples={} quarantined={} supervised_tokens={total_supervised_tokens} steps={steps_executed} loss_start={initial_loss:.6} loss_end={final_loss:.6}",
            report.samples.len(),
            report.quarantined_line_numbers.len()
        ))
    } else {
        Ok(format!(
            "tv-train {subcmd}: dataset={dataset_path} samples={} quarantined={} steps={steps_executed} loss_start={initial_loss:.6} loss_end={final_loss:.6}",
            report.samples.len(),
            report.quarantined_line_numbers.len()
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
        "train" => {
            if let Some(path) = extract_dataset_arg(args)? {
                return run_jsonl_dataset_training("train", path, false);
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
                "tv-train {subcmd}: steps=6 loss_start={first:.6} loss_end={last:.6}"
            ))
        }
        "sft" => {
            if let Some(path) = extract_dataset_arg(args)? {
                return run_jsonl_dataset_training("sft", path, true);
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
                "tv-train sft: seq_len={} supervised_assistant_tokens={supervised}",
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
                "tv-train lora: rank={} d_b_len={}",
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
            let gate = evaluate_fpr_clopper_pearson_95(0, 3000, 0.001)?;
            Ok(format!(
                "tv-train eval: benign_n={} upper95_fpr={:.6} meets_0.1pct={}",
                gate.benign_total, gate.clopper_pearson_upper_95, gate.meets_thousandth_gate
            ))
        }
        "export" | "verify" => {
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
                "tv-train {subcmd}: verified=true cosine={:.6} topk_match={}",
                rep.min_same_id_embedding_cosine, rep.legacy_topk_exact_match
            ))
        }
        "--help" | "-h" | "help" => Ok(concat!(
            "tv-train (Tensvode ",
            env!("CARGO_PKG_VERSION"),
            ") — subcommands: smoke | train | sft | dpo | lora | qlora | distill | prune | eval | export | verify | help"
        )
        .to_string()),
        _ => Ok(format!(
            "tv-train unknown subcommand `{subcmd}`; run `tv-train help`"
        )),
    }
}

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
