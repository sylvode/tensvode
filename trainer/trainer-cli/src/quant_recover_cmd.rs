//! Quantization, LoRA/QLoRA, distillation/pruning, recovery/handoff, and eval/export/verify
//! subcommand handlers extracted from `trainer-cli/src/lib.rs`.

use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distillation_core::{DistillationConfig, LayerTapSpec, TeacherPredictor};
use tensvode_distillation_online::run_online_distillation_step;
use tensvode_distillation_prune::wanda_output_channel_importance;
use tensvode_engine_sdk::create_tier0_engine;
use tensvode_export_core::{ExportRequest, export_signed_safetensors_directory};
use tensvode_export_verify::verify_exported_artifact_against_reference;
use tensvode_finetune_core::LoraHyperparams;
use tensvode_finetune_lora::{init_dora_branch, lora_forward_and_backward};
use tensvode_finetune_qlora::FrozenNf4BaseMatrix;
use tensvode_trainer_eval::evaluate_fpr_clopper_pearson_95;

use crate::rsi_eval::{
    run_real_classification_eval_with_adapter, run_real_generation_eval,
    write_classification_eval_json, write_eval_outcomes_jsonl, write_generation_eval_json,
};
use crate::rsi_export::{export_candidate_artifact, verify_exported_candidate};
use crate::rsi_lora::{RealLoraConfig, run_real_lora_training_with_ckpt};
use crate::rsi_lora_multi::{
    MultiLayerLoraConfig, MultiLayerLoraScope, run_multilayer_lora_training_with_scope,
};
use crate::{
    EngineSdkTeacherAdapter, capabilities_manifest, extract_dataset_arg, extract_opt_str, has_flag,
    parse_opt_f32_strict, parse_opt_f64_strict, parse_opt_u64_strict, parse_opt_usize_strict,
    recover_cli, resolve_training_backend, rsi_cuda_ddp, rsi_cuda_lora, rsi_cuda_lora_multi,
    rsi_metal_lora_multi, rsi_qlora, short_sha, validate_known_flags,
};

pub(crate) fn execute_lora_subcmd(args: &[String]) -> CoreResult<String> {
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
    let mesh_cfg = rsi_cuda_ddp::CudaDistributedMeshConfig::parse_cli_with_rank_flag(
        args,
        1,
        1,
        "--dist-rank",
    )?;
    let _ = mesh_cfg.require_dp_only("lora")?;
    let rank = parse_opt_usize_strict(args, "--rank", 4, 1)?;
    let alpha = parse_opt_f32_strict(args, "--alpha", 8.0, Some(0.0))?;
    let steps = parse_opt_usize_strict(args, "--steps", 6, 1)?;
    let max_seq_len = parse_opt_usize_strict(args, "--max-seq-len", 128, 2)?;
    let lr = parse_opt_f64_strict(args, "--lr", 5e-3, Some(0.0))?;
    let seed = parse_opt_u64_strict(args, "--seed", 42)?;
    if let Some(model_path) = extract_opt_str(args, "--model")? {
        let ds = extract_dataset_arg(args)?.ok_or(CoreError::Config(
            "real LoRA requires --dataset <prx.jsonl>",
        ))?;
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
                let rss_str = mrep
                    .host_rss_bytes
                    .map_or_else(|| "unknown".to_string(), |b| b.to_string());
                let diff_str = drep
                    .max_rank_adapter_diff
                    .map_or_else(|| "unverified".to_string(), |v| format!("{v:.3e}"));
                return Ok(format!(
                    "tv-train lora: mode=real-lora-multi-ddp schema={} requested_backend={req_be} actual_backend=cuda-nccl-ddp requested_topology={} actual_topology={} world_size={} dp={} cp={} tp={} ep={} ctx_baseline={} max_rank_adapter_diff={diff_str} nccl_allreduce_calls={} precision={} artifact_id={} base_model={} base_sha256={} bundle_sha256={} targets={} requested_grad_ckpt={} effective_grad_ckpt={} grad_ckpt={} start_step={} steps_executed={} end_step={} steps={} supervised_tokens={} trainable_scope=lora_multi forward_dev=cuda bwd_dev=cuda opt_dev=cuda base_weight_bytes={} attn_workspace_bytes={} ce_chunk_tokens={} peak_vram_alloc_bytes={} host_rss_bytes={rss_str} cuda_sync_count={} step_ms={:.2} tok_per_s={:.1} diag_loss_before={:.6} diag_loss_after={:.6}",
                    mrep.schema_version,
                    drep.requested_topology.format_compact(),
                    drep.actual_topology.format_compact(),
                    drep.world_size,
                    drep.actual_topology.dp_size,
                    drep.actual_topology.cp_size,
                    drep.actual_topology.tp_size,
                    drep.actual_topology.ep_size,
                    mesh_cfg.context_baseline_tokens,
                    drep.nccl_allreduce_calls,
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
                "metal" => rsi_metal_lora_multi::run_metal_multilayer_lora_training_with_scope(
                    Path::new(model_path),
                    Path::new(ds),
                    manifest,
                    Path::new(out_dir),
                    &mcfg,
                    &scope,
                    resume_ckpt,
                    save_ckpt,
                )?,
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

pub(crate) fn execute_qlora_subcmd(args: &[String]) -> CoreResult<String> {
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
        let ds = extract_dataset_arg(args)?.ok_or(CoreError::Config(
            "real QLoRA requires --dataset <prx.jsonl>",
        ))?;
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

pub(crate) fn execute_distill_subcmd() -> CoreResult<String> {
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

pub(crate) fn execute_prune_subcmd() -> CoreResult<String> {
    let scores = wanda_output_channel_importance(&[0.1, 2.5, 0.3, 1.8], &[1.0, 2.0], 2, 2)?;
    Ok(format!(
        "tv-train prune: wanda_scores=[{:.3},{:.3}]",
        scores[0], scores[1]
    ))
}

pub(crate) fn execute_eval_subcmd(args: &[String]) -> CoreResult<String> {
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

pub(crate) fn execute_export_subcmd(args: &[String]) -> CoreResult<String> {
    let cand_opt = extract_opt_str(args, "--candidate")?
        .or(extract_opt_str(args, "--ckpt")?)
        .or(extract_opt_str(args, "--adapter")?);
    if let Some(cand) = cand_opt {
        let out_dir = extract_opt_str(args, "--out")?.ok_or(CoreError::Config(
            "tv-train export --candidate requires --out <dir>",
        ))?;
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

pub(crate) fn execute_verify_subcmd(args: &[String]) -> CoreResult<String> {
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

pub(crate) fn execute_capabilities_subcmd(args: &[String]) -> CoreResult<String> {
    if has_flag(args, "--json") {
        return Ok(capabilities_manifest::render_capabilities_manifest_json());
    }
    let cuda_compiled = cfg!(feature = "cuda");
    let cuda_live = rsi_cuda_lora::is_live_cuda_training_ready();
    let cuda_sm = rsi_cuda_lora::live_cuda_sm_tag().unwrap_or_else(|| "none".to_string());
    let (cuda_drv_ok, cuda_gpu_count, nccl_live) = rsi_cuda_ddp::probe_live_cuda_nccl_status();
    let cuda_multi_gpu_ddp_ready =
        cuda_compiled && cuda_live && cuda_drv_ok && cuda_gpu_count >= 2 && nccl_live;
    let metal_compiled = cfg!(feature = "metal");
    let metal_live = rsi_metal_lora_multi::ensure_live_metal_training_available().is_ok();
    Ok(format!(
        "tv-train capabilities: cpu_train=verified cuda_feature_compiled={cuda_compiled} cuda_backward_live_gpu={cuda_live} cuda_live_sm={cuda_sm} cuda_gpu_count={cuda_gpu_count} nccl_runtime_live={nccl_live} cuda_multi_gpu_ddp_ready={cuda_multi_gpu_ddp_ready} context_baseline={} cuda_min_precision=fp32 cuda_wired_targets=sft,dpo,grpo,rm,prm,ppo,ddp:nccl,lora:lm_head,lora:gqa_blocks.last.o_proj,lora:multi(all-layers,all-7-projs,grad-ckpt,nccl-ddp),sft:lora-multi-nccl-ddp,modular:nccl m4_trainers=ddp,inkling,moe metal_feature_compiled={metal_compiled} metal_backward_live_gpu={metal_live} metal_wired_targets=lora:multi(all-layers,all-7-projs,grad-ckpt),sft:lora qlora_nf4=cpu_verified gguf_lora_train=unsupported formats=tv-lora-v1,tv-lora-v2,tv-head-v1,TVCKPT17",
        rsi_cuda_ddp::DEFAULT_CONTEXT_BASELINE_TOKENS,
    ))
}

pub(crate) fn execute_recover_subcmd(args: &[String]) -> CoreResult<String> {
    recover_cli::run_recover_cli(args)
}

pub(crate) fn execute_handoff_subcmd(args: &[String]) -> CoreResult<String> {
    recover_cli::run_handoff_cli(args)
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

#[path = "quant_recover_q39_q41.rs"]
pub mod quant_recover_q39_q41;

pub use quant_recover_q39_q41::{
    QUANT_RECOVER_WORKER_EVAL_ENV, QUANT_RECOVER_WORKER_PKG_ENV, QUANT_RECOVER_WORKER_PREFIX,
    QuantRecoverEvalInput, QuantRecoverWorkerOutput,
};

pub(crate) fn execute_quant_recover_subcmd(args: &[String]) -> CoreResult<String> {
    quant_recover_q39_q41::execute_quant_recover_subcmd(args)
}

pub(crate) fn execute_quant_handoff_subcmd(args: &[String]) -> CoreResult<String> {
    quant_recover_q39_q41::execute_quant_handoff_subcmd(args)
}

#[cfg(test)]
#[path = "quant_recover_cli_tests.rs"]
mod quant_recover_cli_tests;
