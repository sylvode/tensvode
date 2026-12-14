//! TV-17: Real End-to-End 4-Bit Double-Quantized NF4 QLoRA Trainer (`tv-lora-v2`).
//!
//! Quantizes every frozen linear weight matrix (`q_proj`, `k_proj`, `v_proj`, `o_proj`,
//! `gate_proj`, `up_proj`, `down_proj`) across ALL active transformer layers into 4-bit
//! double-quantized `FrozenNf4BaseMatrix` (`block_size = 32`), immediately drops the resident
//! FP32 base matrices (retaining ZERO resident FP32 copies of quantized layers during training),
//! executes on-the-fly dequantized forward & exact chain-rule `dX` backward into FP32 LoRA `A/B`
//! adapters updated via AdamW, supports bound `TVCKPT17` resume, and exports a verified deployable
//! `tv-lora-v2` adapter (`magnitude_mode = "qlora_nf4_b32"`).

use std::collections::BTreeMap;
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_engine_sdk::{
    MultiLoraAdapterBundle, MultiLoraTargetEntry, compute_model_identity_receipt,
    load_local_model_engine,
};
use tensvode_finetune_qlora::FrozenNf4BaseMatrix;
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_optimizer_adamw::{AdamWConfig, AdamWOptimizer};
use tensvode_optimizer_core::ShardedParamGrad;
use tensvode_optimizer_state::ParamMomentState;

use crate::rsi_cuda_lora::{load_lora_resume_checkpoint_bound, save_lora_resume_checkpoint_bound};
use crate::rsi_data::ingest_prx_trajectory_jsonl;
use crate::rsi_lora_multi::{
    MultiLayerLoraConfig, MultiLayerLoraScope, MultiLayerLoraTarget, TV_LORA_V2_SCHEMA,
    TargetUpdateStat, read_current_host_rss_bytes,
};
use crate::rsi_post_train::DeterministicParamRegistry;
use crate::rsi_sft::{
    CheckpointSemanticBinding, MaskedSftSample, build_prx_assistant_sft_mask, l2_diff,
};

pub const QLORA_NF4_BLOCK_SIZE: usize = 32;

#[derive(Clone, Debug)]
pub struct QloraTrainingReport {
    pub artifact_id: String,
    pub schema_version: String,
    pub base_model_id: String,
    pub base_sha256_before: String,
    pub base_sha256_after: String,
    pub bundle_sha256: String,
    pub target_stats: Vec<TargetUpdateStat>,
    pub quantized_layers: usize,
    pub nf4_base_bytes: usize,
    pub fp32_equiv_bytes: usize,
    pub compression_ratio: f64,
    pub start_step: u64,
    pub steps_executed: usize,
    pub end_step: u64,
    pub supervised_tokens: usize,
    pub diag_loss_before: f64,
    pub diag_loss_after: f64,
    pub host_rss_bytes: Option<usize>,
}

struct Nf4GqaLayer {
    attn_norm_w: Vec<f32>,
    attn_norm_eps: f32,
    q_proj: FrozenNf4BaseMatrix,
    k_proj: FrozenNf4BaseMatrix,
    v_proj: FrozenNf4BaseMatrix,
    o_proj: FrozenNf4BaseMatrix,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    rope_theta: f32,
    ffn_norm_w: Vec<f32>,
    ffn_norm_eps: f32,
    gate_proj: FrozenNf4BaseMatrix,
    up_proj: FrozenNf4BaseMatrix,
    down_proj: FrozenNf4BaseMatrix,
}

struct Nf4ModelSnapshot {
    vocab_size: usize,
    hidden_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    embedding_table: Vec<f32>,
    final_norm_w: Vec<f32>,
    final_norm_eps: f32,
    lm_head_w: Vec<f32>,
    layers: Vec<Nf4GqaLayer>,
    nf4_base_bytes: usize,
    fp32_equiv_bytes: usize,
}

impl Nf4ModelSnapshot {
    fn quantize_and_drop_fp32_backbone(model_dir: &Path) -> CoreResult<Self> {
        let engine = load_local_model_engine(model_dir)?;
        let model = engine.model();
        if model.gqa_blocks.is_empty() {
            return Err(CoreError::Config(
                "QLoRA requires a HuggingFace model with >= 1 physical GQA layer",
            ));
        }

        let mut layers = Vec::with_capacity(model.gqa_blocks.len());
        let mut nf4_base_bytes = 0_usize;
        let mut fp32_equiv_bytes = 0_usize;

        let quant_linear = |w: &[f32],
                            in_f: usize,
                            out_f: usize,
                            nf4_b: &mut usize,
                            fp32_b: &mut usize|
         -> CoreResult<FrozenNf4BaseMatrix> {
            let m = FrozenNf4BaseMatrix::quantize_from_f32(w, in_f, out_f, QLORA_NF4_BLOCK_SIZE)?;
            *nf4_b += m.compressed_bytes();
            *fp32_b += w.len() * 4;
            Ok(m)
        };

        for (anorm, gqa, fnorm, ffn) in &model.gqa_blocks {
            layers.push(Nf4GqaLayer {
                attn_norm_w: anorm.weight.clone(),
                attn_norm_eps: anorm.eps,
                q_proj: quant_linear(
                    &gqa.q_proj.weight,
                    gqa.q_proj.in_features,
                    gqa.q_proj.out_features,
                    &mut nf4_base_bytes,
                    &mut fp32_equiv_bytes,
                )?,
                k_proj: quant_linear(
                    &gqa.k_proj.weight,
                    gqa.k_proj.in_features,
                    gqa.k_proj.out_features,
                    &mut nf4_base_bytes,
                    &mut fp32_equiv_bytes,
                )?,
                v_proj: quant_linear(
                    &gqa.v_proj.weight,
                    gqa.v_proj.in_features,
                    gqa.v_proj.out_features,
                    &mut nf4_base_bytes,
                    &mut fp32_equiv_bytes,
                )?,
                o_proj: quant_linear(
                    &gqa.o_proj.weight,
                    gqa.o_proj.in_features,
                    gqa.o_proj.out_features,
                    &mut nf4_base_bytes,
                    &mut fp32_equiv_bytes,
                )?,
                q_bias: gqa.q_bias.clone(),
                k_bias: gqa.k_bias.clone(),
                v_bias: gqa.v_bias.clone(),
                rope_theta: gqa.rope_theta,
                ffn_norm_w: fnorm.weight.clone(),
                ffn_norm_eps: fnorm.eps,
                gate_proj: quant_linear(
                    &ffn.gate_proj.weight,
                    ffn.gate_proj.in_features,
                    ffn.gate_proj.out_features,
                    &mut nf4_base_bytes,
                    &mut fp32_equiv_bytes,
                )?,
                up_proj: quant_linear(
                    &ffn.up_proj.weight,
                    ffn.up_proj.in_features,
                    ffn.up_proj.out_features,
                    &mut nf4_base_bytes,
                    &mut fp32_equiv_bytes,
                )?,
                down_proj: quant_linear(
                    &ffn.down_proj.weight,
                    ffn.down_proj.in_features,
                    ffn.down_proj.out_features,
                    &mut nf4_base_bytes,
                    &mut fp32_equiv_bytes,
                )?,
            });
        }

        let snap = Self {
            vocab_size: model.config.vocab_size,
            hidden_dim: model.config.hidden_dim,
            num_q_heads: model.config.num_q_heads,
            num_kv_heads: model.config.num_kv_heads,
            head_dim: model.config.head_dim,
            embedding_table: model.embedding.table.clone(),
            final_norm_w: model.final_norm.weight.clone(),
            final_norm_eps: model.final_norm.eps,
            lm_head_w: model.heads.lm_head.weight.clone(),
            layers,
            nf4_base_bytes,
            fp32_equiv_bytes,
        };
        // Drop the full FP32 engine immediately so no resident FP32 backbone remains!
        drop(engine);
        Ok(snap)
    }
}

/// Runs real end-to-end 4-bit NF4 double-quantized QLoRA training on a HuggingFace model.
#[allow(clippy::too_many_arguments)]
pub fn run_real_qlora_training(
    model_dir: &Path,
    dataset_path: &Path,
    manifest_path: Option<&Path>,
    out_dir: &Path,
    cfg: &MultiLayerLoraConfig,
    scope: &MultiLayerLoraScope,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<QloraTrainingReport> {
    if cfg.rank == 0 || cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err(CoreError::Config(
            "QLoRA requires rank >= 1, steps >= 1, finite lr > 0",
        ));
    }

    let raw_jsonl = std::fs::read_to_string(dataset_path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read dataset {}: {e}",
            dataset_path.display()
        ))
    })?;
    let ingest = ingest_prx_trajectory_jsonl(&raw_jsonl, manifest_path, true)?;
    ingest.require_trainable()?;

    let model_id = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("hf-model")
        .to_string();
    let receipt_before = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-qlora-nf4-train",
        None,
        Some(&cfg.run_id),
    )?;

    // Quantize all layer matrices to 4-bit NF4 and drop resident FP32 backbone immediately.
    let nf4_model = Nf4ModelSnapshot::quantize_and_drop_fp32_backbone(model_dir)?;
    let start_layer = scope.resolve_start_layer(nf4_model.layers.len());

    let tok_bytes = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;
    let encode_fn = |text: &str| -> CoreResult<Vec<u32>> {
        let enc = tokenizer.encode_bytes(text.as_bytes(), None)?;
        Ok(enc.tokens.into_iter().map(|t| t.0).collect())
    };

    let mut masked = Vec::new();
    let mut supervised_tokens = 0_usize;
    for s in &ingest.accepted {
        let m = build_prx_assistant_sft_mask(s, &encode_fn, cfg.max_seq_len)?;
        if m.supervised_tokens > 0 {
            supervised_tokens += m.supervised_tokens;
            masked.push(m);
        }
    }
    if masked.is_empty() {
        return Err(CoreError::Config(
            "QLoRA dataset produced zero supervised assistant tokens",
        ));
    }

    let scaling = cfg.alpha / (cfg.rank as f32);
    let mut prng = cfg.seed ^ 0x4F4E_F471_2026_0017;
    let mut next_a = |in_f: usize, r: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(in_f * r);
        let std_scale = 0.05_f32 / (in_f.max(1) as f32).sqrt();
        for _ in 0..(in_f * r) {
            prng ^= prng << 13;
            prng ^= prng >> 7;
            prng ^= prng << 17;
            let u = ((prng & 0xFFFF) as f32 / 32768.0) - 1.0;
            out.push(u * std_scale);
        }
        out
    };

    let mut targets: Vec<MultiLayerLoraTarget> = Vec::new();
    let mut reg_keys: Vec<String> = Vec::new();
    for (l, layer) in nf4_model.layers.iter().enumerate().skip(start_layer) {
        for proj_name in &scope.target_projs {
            let (in_f, out_f, canonical_key) = match proj_name.as_str() {
                "q_proj" => (
                    layer.q_proj.in_features,
                    layer.q_proj.out_features,
                    format!("model.layers.{l}.self_attn.q_proj"),
                ),
                "k_proj" => (
                    layer.k_proj.in_features,
                    layer.k_proj.out_features,
                    format!("model.layers.{l}.self_attn.k_proj"),
                ),
                "v_proj" => (
                    layer.v_proj.in_features,
                    layer.v_proj.out_features,
                    format!("model.layers.{l}.self_attn.v_proj"),
                ),
                "o_proj" => (
                    layer.o_proj.in_features,
                    layer.o_proj.out_features,
                    format!("model.layers.{l}.self_attn.o_proj"),
                ),
                "gate_proj" => (
                    layer.gate_proj.in_features,
                    layer.gate_proj.out_features,
                    format!("model.layers.{l}.mlp.gate_proj"),
                ),
                "up_proj" => (
                    layer.up_proj.in_features,
                    layer.up_proj.out_features,
                    format!("model.layers.{l}.mlp.up_proj"),
                ),
                "down_proj" => (
                    layer.down_proj.in_features,
                    layer.down_proj.out_features,
                    format!("model.layers.{l}.mlp.down_proj"),
                ),
                _ => {
                    return Err(CoreError::Config("unsupported projection for QLoRA"));
                }
            };
            reg_keys.push(format!("{canonical_key}.lora_a"));
            reg_keys.push(format!("{canonical_key}.lora_b"));
            targets.push(MultiLayerLoraTarget {
                layer_idx: l,
                proj_name: proj_name.clone(),
                canonical_key,
                in_features: in_f,
                out_features: out_f,
                rank: cfg.rank,
                alpha: cfg.alpha,
                scaling,
                lora_a: next_a(in_f, cfg.rank),
                lora_b: vec![0.0_f32; cfg.rank * out_f],
            });
        }
    }

    let registry = DeterministicParamRegistry::from_canonical_keys(&reg_keys);
    let mut binding_params = Vec::with_capacity(targets.len() * 2);
    for t in &targets {
        let ka = format!("{}.lora_a", t.canonical_key);
        let kb = format!("{}.lora_b", t.canonical_key);
        binding_params.push((registry.key_to_id[&ka], ka, t.lora_a.len()));
        binding_params.push((registry.key_to_id[&kb], kb, t.lora_b.len()));
    }
    let ckpt_binding = CheckpointSemanticBinding {
        algorithm: format!("qlora-nf4-b{QLORA_NF4_BLOCK_SIZE}-v2"),
        rank: Some(cfg.rank),
        alpha_bits: Some(cfg.alpha.to_bits()),
        registry_digest: registry.registry_sha256.clone(),
        params: binding_params,
    };

    let init_weights: Vec<(Vec<f32>, Vec<f32>)> = targets
        .iter()
        .map(|t| (t.lora_a.clone(), t.lora_b.clone()))
        .collect();

    let eval_diag = |cur_targets: &[MultiLayerLoraTarget]| -> CoreResult<f64> {
        let mut sum = 0.0_f64;
        for s in &masked {
            let (loss, _) = qlora_forward_and_backward(&nf4_model, s, start_layer, cur_targets)?;
            sum += loss;
        }
        Ok(sum / (masked.len().max(1) as f64))
    };

    let diag_loss_before = eval_diag(&targets)?;

    let mut opt = AdamWOptimizer::new(AdamWConfig {
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });
    let mut global_step = 0_u64;
    let mut sampler_cursor = 0_usize;

    if let Some(rp) = resume_ckpt {
        let loaded = load_lora_resume_checkpoint_bound(
            rp,
            &receipt_before.base_sha256,
            &ingest.dataset_sha256,
            &ckpt_binding,
        )?;
        global_step = loaded.inner.global_step;
        sampler_cursor = loaded.inner.sampler_cursor;
        opt.step_t = loaded.inner.optimizer.step_count;
        for t in &mut targets {
            let pid_a = registry.key_to_id[&format!("{}.lora_a", t.canonical_key)];
            let pid_b = registry.key_to_id[&format!("{}.lora_b", t.canonical_key)];
            let aw = loaded
                .inner
                .master_weights
                .get(&pid_a)
                .ok_or(CoreError::ArtifactCorrupted("missing QLoRA A in ckpt"))?;
            let bw = loaded
                .inner
                .master_weights
                .get(&pid_b)
                .ok_or(CoreError::ArtifactCorrupted("missing QLoRA B in ckpt"))?;
            t.lora_a.clone_from(aw);
            t.lora_b.clone_from(bw);
            for pid in [pid_a, pid_b] {
                if let Some(mom) = loaded.inner.optimizer.moments.get(&pid) {
                    opt.states.insert(
                        pid,
                        tensvode_optimizer_adamw::AdamWMoments {
                            m: mom.exp_avg.clone(),
                            v: mom.exp_avg_sq.clone(),
                        },
                    );
                }
            }
        }
    }
    let start_step = global_step;

    let mut steps_executed = 0_usize;
    while (global_step as usize) < cfg.steps {
        let sample = &masked[sampler_cursor % masked.len()];
        sampler_cursor += 1;
        let (_loss, grads) = qlora_forward_and_backward(&nf4_model, sample, start_layer, &targets)?;
        let mut pgs = Vec::with_capacity(targets.len() * 2);
        for (idx, t) in targets.iter_mut().enumerate() {
            let (ga, gb) = &grads[idx];
            if ga.iter().any(|v| !v.is_finite()) || gb.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "non-finite QLoRA NF4 gradient detected",
                ));
            }
            let pid_a = registry.key_to_id[&format!("{}.lora_a", t.canonical_key)];
            let pid_b = registry.key_to_id[&format!("{}.lora_b", t.canonical_key)];
            pgs.push(ShardedParamGrad {
                param_id: pid_a,
                shard_groups: 0,
                weight_decay: false,
                master_weights: std::mem::take(&mut t.lora_a),
                grads: ga.clone(),
            });
            pgs.push(ShardedParamGrad {
                param_id: pid_b,
                shard_groups: 0,
                weight_decay: false,
                master_weights: std::mem::take(&mut t.lora_b),
                grads: gb.clone(),
            });
        }
        opt.step(&mut pgs, cfg.lr)?;
        for (idx, t) in targets.iter_mut().enumerate() {
            t.lora_a = std::mem::take(&mut pgs[idx * 2].master_weights);
            t.lora_b = std::mem::take(&mut pgs[idx * 2 + 1].master_weights);
        }
        global_step += 1;
        steps_executed += 1;
    }

    if let Some(sp) = save_ckpt {
        let mut tensors = Vec::with_capacity(targets.len() * 2);
        let mut moments = BTreeMap::new();
        for t in &targets {
            let pid_a = registry.key_to_id[&format!("{}.lora_a", t.canonical_key)];
            let pid_b = registry.key_to_id[&format!("{}.lora_b", t.canonical_key)];
            tensors.push((pid_a.0, t.lora_a.clone()));
            tensors.push((pid_b.0, t.lora_b.clone()));
            for pid in [pid_a, pid_b] {
                if let Some(m) = opt.states.get(&pid) {
                    moments.insert(
                        pid,
                        ParamMomentState {
                            exp_avg: m.m.clone(),
                            exp_avg_sq: m.v.clone(),
                        },
                    );
                }
            }
        }
        save_lora_resume_checkpoint_bound(
            sp,
            &receipt_before.base_sha256,
            &ingest.dataset_sha256,
            &cfg.run_id,
            global_step,
            sampler_cursor,
            cfg.seed,
            tensors,
            moments,
            opt.step_t,
            &ckpt_binding,
        )?;
    }

    let diag_loss_after = eval_diag(&targets)?;
    let receipt_after = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-qlora-nf4-train",
        None,
        Some(&cfg.run_id),
    )?;
    if receipt_before.base_sha256 != receipt_after.base_sha256 {
        return Err(CoreError::ArtifactVerify(
            "frozen base model SHA-256 mutated during QLoRA training",
        ));
    }

    let mut target_stats = Vec::with_capacity(targets.len());
    for (t, (ia, ib)) in targets.iter().zip(init_weights.iter()) {
        target_stats.push(TargetUpdateStat {
            canonical_key: t.canonical_key.clone(),
            lora_a_delta_l2: l2_diff(ia, &t.lora_a),
            lora_b_delta_l2: l2_diff(ib, &t.lora_b),
        });
    }

    let mut bundle = MultiLoraAdapterBundle {
        schema_version: TV_LORA_V2_SCHEMA.to_string(),
        artifact_id: cfg.artifact_id.clone(),
        run_id: cfg.run_id.clone(),
        magnitude_mode: format!("qlora_nf4_b{QLORA_NF4_BLOCK_SIZE}"),
        base_model_id: model_id.clone(),
        base_sha256: receipt_after.base_sha256.clone(),
        tokenizer_sha256: receipt_after.tokenizer_sha256.clone(),
        registry_sha256: registry.registry_sha256,
        weights_sha256: String::new(),
        bundle_sha256: String::new(),
        targets: targets
            .iter()
            .map(|t| MultiLoraTargetEntry {
                canonical_key: t.canonical_key.clone(),
                layer_idx: t.layer_idx,
                in_features: t.in_features,
                out_features: t.out_features,
                rank: t.rank,
                alpha: t.alpha,
                scaling: t.scaling,
                lora_a_sha256: String::new(),
                lora_b_sha256: String::new(),
                lora_a: t.lora_a.clone(),
                lora_b: t.lora_b.clone(),
            })
            .collect(),
    };
    bundle.save_to_dir(out_dir)?;

    let compression_ratio =
        (nf4_model.fp32_equiv_bytes as f64) / (nf4_model.nf4_base_bytes.max(1) as f64);

    Ok(QloraTrainingReport {
        artifact_id: cfg.artifact_id.clone(),
        schema_version: TV_LORA_V2_SCHEMA.to_string(),
        base_model_id: model_id,
        base_sha256_before: receipt_before.base_sha256,
        base_sha256_after: receipt_after.base_sha256,
        bundle_sha256: bundle.bundle_sha256,
        target_stats,
        quantized_layers: nf4_model.layers.len(),
        nf4_base_bytes: nf4_model.nf4_base_bytes,
        fp32_equiv_bytes: nf4_model.fp32_equiv_bytes,
        compression_ratio,
        start_step,
        steps_executed,
        end_step: global_step,
        supervised_tokens,
        diag_loss_before,
        diag_loss_after,
        host_rss_bytes: read_current_host_rss_bytes(),
    })
}

struct Nf4LayerCache {
    x_in: Vec<Vec<f64>>,
    n1: Vec<Vec<f64>>,
    r1: Vec<f64>,
    q: Vec<Vec<f64>>,
    k: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
    attn_probs: Vec<Vec<Vec<f64>>>,
    attn_ctx: Vec<Vec<f64>>,
    x_mid: Vec<Vec<f64>>,
    n2: Vec<Vec<f64>>,
    r2: Vec<f64>,
    gate: Vec<Vec<f64>>,
    up: Vec<Vec<f64>>,
    sg: Vec<Vec<f64>>,
    act: Vec<Vec<f64>>,
}

/// On-the-fly dequantized NF4 matmul: dequantizes one ephemeral matrix, runs matvec across all
/// tokens, and immediately drops the temporary buffer (never stores resident FP32 base weights).
fn nf4_matvec_seq_f64(xs: &[Vec<f64>], w: &FrozenNf4BaseMatrix, out: &mut [Vec<f64>]) {
    let ephem = w.dequantize_to_f32();
    for (x, o) in xs.iter().zip(out.iter_mut()) {
        matvec_f64(x, &ephem, w.in_features, w.out_features, o);
    }
}

fn nf4_matvec_t_seq_f64(ys: &[Vec<f64>], w: &FrozenNf4BaseMatrix, out: &mut [Vec<f64>], add: bool) {
    let ephem = w.dequantize_to_f32();
    for (y, o) in ys.iter().zip(out.iter_mut()) {
        if add {
            matvec_t_add_f64(y, &ephem, w.in_features, w.out_features, o);
        } else {
            matvec_t_f64(y, &ephem, w.in_features, w.out_features, o);
        }
    }
}

fn qlora_forward_and_backward(
    model: &Nf4ModelSnapshot,
    sample: &MaskedSftSample,
    start_layer: usize,
    targets: &[MultiLayerLoraTarget],
) -> CoreResult<(f64, Vec<crate::rsi_lora_multi::LoraGradPair>)> {
    let seq_len = sample.input_ids.len();
    let h_dim = model.hidden_dim;
    let v_dim = model.vocab_size;
    let num_q = model.num_q_heads;
    let num_kv = model.num_kv_heads;
    let head_dim = model.head_dim;
    let gqa_ratio = (num_q / num_kv.max(1)).max(1);
    let q_dim = num_q * head_dim;
    let kv_dim = num_kv * head_dim;

    let sup_count = sample.target_ids.iter().filter(|t| t.is_some()).count();
    if sup_count == 0 {
        return Err(CoreError::Config("zero supervised positions in sample"));
    }
    let inv_sup = 1.0_f64 / (sup_count as f64);

    let mut target_map: BTreeMap<(usize, &str), usize> = BTreeMap::new();
    for (idx, t) in targets.iter().enumerate() {
        target_map.insert((t.layer_idx, t.proj_name.as_str()), idx);
    }

    let mut x: Vec<Vec<f64>> = Vec::with_capacity(seq_len);
    for &tok_id in &sample.input_ids {
        let tid = (tok_id as usize).min(v_dim - 1);
        let row = &model.embedding_table[tid * h_dim..(tid + 1) * h_dim];
        x.push(row.iter().map(|&v| f64::from(v)).collect());
    }

    let scale = 1.0_f64 / (head_dim as f64).sqrt();
    let mut caches: Vec<Option<Nf4LayerCache>> = Vec::with_capacity(model.layers.len());
    for (l, layer) in model.layers.iter().enumerate() {
        let mut n1 = vec![vec![0.0_f64; h_dim]; seq_len];
        let mut r1 = vec![0.0_f64; seq_len];
        for t in 0..seq_len {
            r1[t] = rmsnorm_fwd_f64(&x[t], &layer.attn_norm_w, layer.attn_norm_eps, &mut n1[t]);
        }
        let mut q = vec![vec![0.0_f64; q_dim]; seq_len];
        let mut k = vec![vec![0.0_f64; kv_dim]; seq_len];
        let mut v = vec![vec![0.0_f64; kv_dim]; seq_len];
        nf4_matvec_seq_f64(&n1, &layer.q_proj, &mut q);
        nf4_matvec_seq_f64(&n1, &layer.k_proj, &mut k);
        nf4_matvec_seq_f64(&n1, &layer.v_proj, &mut v);

        for t in 0..seq_len {
            if let Some(&idx) = target_map.get(&(l, "q_proj")) {
                add_lora_fwd(&n1[t], &targets[idx], &mut q[t]);
            }
            if let Some(&idx) = target_map.get(&(l, "k_proj")) {
                add_lora_fwd(&n1[t], &targets[idx], &mut k[t]);
            }
            if let Some(&idx) = target_map.get(&(l, "v_proj")) {
                add_lora_fwd(&n1[t], &targets[idx], &mut v[t]);
            }
            if let Some(ref b) = layer.q_bias {
                for (d, &bv) in q[t].iter_mut().zip(b.iter()) {
                    *d += f64::from(bv);
                }
            }
            if let Some(ref b) = layer.k_bias {
                for (d, &bv) in k[t].iter_mut().zip(b.iter()) {
                    *d += f64::from(bv);
                }
            }
            if let Some(ref b) = layer.v_bias {
                for (d, &bv) in v[t].iter_mut().zip(b.iter()) {
                    *d += f64::from(bv);
                }
            }
            if head_dim >= 2 && head_dim % 2 == 0 {
                apply_rope_token_f64(&mut q[t], t, num_q, head_dim, layer.rope_theta, false);
                apply_rope_token_f64(&mut k[t], t, num_kv, head_dim, layer.rope_theta, false);
            }
        }

        let mut attn_probs = vec![vec![Vec::new(); seq_len]; num_q];
        let mut attn_ctx = vec![vec![0.0_f64; q_dim]; seq_len];
        for h in 0..num_q {
            let kvh = h / gqa_ratio;
            for t in 0..seq_len {
                let mut scores = vec![0.0_f64; t + 1];
                let mut max_s = f64::NEG_INFINITY;
                for s in 0..=t {
                    let mut dot = 0.0_f64;
                    for d in 0..head_dim {
                        dot += q[t][h * head_dim + d] * k[s][kvh * head_dim + d];
                    }
                    let sc = dot * scale;
                    scores[s] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0_f64;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum_e += *sc;
                }
                for sc in &mut scores {
                    *sc /= sum_e;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0_f64;
                    for (s, &p) in scores.iter().enumerate() {
                        acc += p * v[s][kvh * head_dim + d];
                    }
                    attn_ctx[t][h * head_dim + d] = acc;
                }
                attn_probs[h][t] = scores;
            }
        }

        let mut x_mid = vec![vec![0.0_f64; h_dim]; seq_len];
        nf4_matvec_seq_f64(&attn_ctx, &layer.o_proj, &mut x_mid);
        for t in 0..seq_len {
            if let Some(&idx) = target_map.get(&(l, "o_proj")) {
                add_lora_fwd(&attn_ctx[t], &targets[idx], &mut x_mid[t]);
            }
            for j in 0..h_dim {
                x_mid[t][j] += x[t][j];
            }
        }

        let f_dim = layer.gate_proj.out_features;
        let mut n2 = vec![vec![0.0_f64; h_dim]; seq_len];
        let mut r2 = vec![0.0_f64; seq_len];
        for t in 0..seq_len {
            r2[t] = rmsnorm_fwd_f64(&x_mid[t], &layer.ffn_norm_w, layer.ffn_norm_eps, &mut n2[t]);
        }
        let mut gate = vec![vec![0.0_f64; f_dim]; seq_len];
        let mut up = vec![vec![0.0_f64; f_dim]; seq_len];
        nf4_matvec_seq_f64(&n2, &layer.gate_proj, &mut gate);
        nf4_matvec_seq_f64(&n2, &layer.up_proj, &mut up);

        let mut sg = vec![vec![0.0_f64; f_dim]; seq_len];
        let mut act = vec![vec![0.0_f64; f_dim]; seq_len];
        for t in 0..seq_len {
            if let Some(&idx) = target_map.get(&(l, "gate_proj")) {
                add_lora_fwd(&n2[t], &targets[idx], &mut gate[t]);
            }
            if let Some(&idx) = target_map.get(&(l, "up_proj")) {
                add_lora_fwd(&n2[t], &targets[idx], &mut up[t]);
            }
            for f in 0..f_dim {
                let sig = 1.0 / (1.0 + (-gate[t][f]).exp());
                sg[t][f] = gate[t][f] * sig;
                act[t][f] = sg[t][f] * up[t][f];
            }
        }
        let mut x_out = vec![vec![0.0_f64; h_dim]; seq_len];
        nf4_matvec_seq_f64(&act, &layer.down_proj, &mut x_out);
        for t in 0..seq_len {
            if let Some(&idx) = target_map.get(&(l, "down_proj")) {
                add_lora_fwd(&act[t], &targets[idx], &mut x_out[t]);
            }
            for j in 0..h_dim {
                x_out[t][j] += x_mid[t][j];
            }
        }

        if l >= start_layer {
            caches.push(Some(Nf4LayerCache {
                x_in: x,
                n1,
                r1,
                q,
                k,
                v,
                attn_probs,
                attn_ctx,
                x_mid,
                n2,
                r2,
                gate,
                up,
                sg,
                act,
            }));
        } else {
            caches.push(None);
        }
        x = x_out;
    }

    // Final RMSNorm + LM head CE loss & d_x.
    let mut total_loss = 0.0_f64;
    let mut d_x = vec![vec![0.0_f64; h_dim]; seq_len];
    let mut fh = vec![0.0_f64; h_dim];
    let mut logits = vec![0.0_f64; v_dim];
    let mut d_fh = vec![0.0_f64; h_dim];
    for (t, tgt_opt) in sample.target_ids.iter().enumerate() {
        let Some(tgt) = *tgt_opt else {
            continue;
        };
        let rf = rmsnorm_fwd_f64(&x[t], &model.final_norm_w, model.final_norm_eps, &mut fh);
        matvec_f64(&fh, &model.lm_head_w, h_dim, v_dim, &mut logits);
        let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let z_tgt = logits[tgt];
        let mut sum_exp = 0.0_f64;
        for l in &mut logits {
            *l = (*l - max_l).exp();
            sum_exp += *l;
        }
        total_loss += (max_l + sum_exp.ln()) - z_tgt;
        let inv_sum = 1.0 / sum_exp;
        for (v_idx, l) in logits.iter_mut().enumerate() {
            let mut d = *l * inv_sum;
            if v_idx == tgt {
                d -= 1.0;
            }
            *l = d * inv_sup;
        }
        matvec_t_f64(&logits, &model.lm_head_w, h_dim, v_dim, &mut d_fh);
        rmsnorm_bwd_f64(&x[t], &model.final_norm_w, rf, &d_fh, &mut d_x[t]);
    }

    let mut grads: Vec<(Vec<f32>, Vec<f32>)> = targets
        .iter()
        .map(|t| (vec![0.0_f32; t.lora_a.len()], vec![0.0_f32; t.lora_b.len()]))
        .collect();

    for l in (start_layer..model.layers.len()).rev() {
        let layer = &model.layers[l];
        let c = caches[l]
            .as_ref()
            .ok_or(CoreError::InvalidLayout("missing NF4 forward cache"))?;
        let f_dim = layer.gate_proj.out_features;

        let mut d_act = vec![vec![0.0_f64; f_dim]; seq_len];
        nf4_matvec_t_seq_f64(&d_x, &layer.down_proj, &mut d_act, false);
        let mut d_g = vec![vec![0.0_f64; f_dim]; seq_len];
        let mut d_u = vec![vec![0.0_f64; f_dim]; seq_len];
        for t in 0..seq_len {
            if let Some(&tidx) = target_map.get(&(l, "down_proj")) {
                let (ref mut ga, ref mut gb) = grads[tidx];
                add_lora_bwd(&c.act[t], &d_x[t], &targets[tidx], ga, gb, &mut d_act[t]);
            }
            for f in 0..f_dim {
                let sig = 1.0 / (1.0 + (-c.gate[t][f]).exp());
                let d_silu = sig * (1.0 + c.gate[t][f] * (1.0 - sig));
                d_u[t][f] = d_act[t][f] * c.sg[t][f];
                d_g[t][f] = d_act[t][f] * c.up[t][f] * d_silu;
            }
        }
        let mut d_n2 = vec![vec![0.0_f64; h_dim]; seq_len];
        nf4_matvec_t_seq_f64(&d_g, &layer.gate_proj, &mut d_n2, false);
        nf4_matvec_t_seq_f64(&d_u, &layer.up_proj, &mut d_n2, true);
        let mut d_x_mid = vec![vec![0.0_f64; h_dim]; seq_len];
        for t in 0..seq_len {
            if let Some(&tidx) = target_map.get(&(l, "gate_proj")) {
                let (ref mut ga, ref mut gb) = grads[tidx];
                add_lora_bwd(&c.n2[t], &d_g[t], &targets[tidx], ga, gb, &mut d_n2[t]);
            }
            if let Some(&tidx) = target_map.get(&(l, "up_proj")) {
                let (ref mut ga, ref mut gb) = grads[tidx];
                add_lora_bwd(&c.n2[t], &d_u[t], &targets[tidx], ga, gb, &mut d_n2[t]);
            }
            rmsnorm_bwd_f64(
                &c.x_mid[t],
                &layer.ffn_norm_w,
                c.r2[t],
                &d_n2[t],
                &mut d_x_mid[t],
            );
            for j in 0..h_dim {
                d_x_mid[t][j] += d_x[t][j];
            }
        }

        let mut d_attn_ctx = vec![vec![0.0_f64; q_dim]; seq_len];
        nf4_matvec_t_seq_f64(&d_x_mid, &layer.o_proj, &mut d_attn_ctx, false);
        for t in 0..seq_len {
            if let Some(&tidx) = target_map.get(&(l, "o_proj")) {
                let (ref mut ga, ref mut gb) = grads[tidx];
                add_lora_bwd(
                    &c.attn_ctx[t],
                    &d_x_mid[t],
                    &targets[tidx],
                    ga,
                    gb,
                    &mut d_attn_ctx[t],
                );
            }
        }

        let need_qkv = l > start_layer
            || target_map.contains_key(&(l, "q_proj"))
            || target_map.contains_key(&(l, "k_proj"))
            || target_map.contains_key(&(l, "v_proj"));
        if !need_qkv {
            break;
        }

        let mut d_q = vec![vec![0.0_f64; q_dim]; seq_len];
        let mut d_k = vec![vec![0.0_f64; kv_dim]; seq_len];
        let mut d_v = vec![vec![0.0_f64; kv_dim]; seq_len];
        for h in 0..num_q {
            let kvh = h / gqa_ratio;
            for t in 0..seq_len {
                let probs = &c.attn_probs[h][t];
                let mut d_p = vec![0.0_f64; t + 1];
                let mut dot_p_dp = 0.0_f64;
                for s in 0..=t {
                    let mut dp_s = 0.0_f64;
                    for d in 0..head_dim {
                        let go = d_attn_ctx[t][h * head_dim + d];
                        d_v[s][kvh * head_dim + d] += probs[s] * go;
                        dp_s += go * c.v[s][kvh * head_dim + d];
                    }
                    d_p[s] = dp_s;
                    dot_p_dp += probs[s] * dp_s;
                }
                for s in 0..=t {
                    let d_score = probs[s] * (d_p[s] - dot_p_dp) * scale;
                    for d in 0..head_dim {
                        d_q[t][h * head_dim + d] += d_score * c.k[s][kvh * head_dim + d];
                        d_k[s][kvh * head_dim + d] += d_score * c.q[t][h * head_dim + d];
                    }
                }
            }
        }
        if head_dim >= 2 && head_dim % 2 == 0 {
            for t in 0..seq_len {
                apply_rope_token_f64(&mut d_q[t], t, num_q, head_dim, layer.rope_theta, true);
                apply_rope_token_f64(&mut d_k[t], t, num_kv, head_dim, layer.rope_theta, true);
            }
        }

        let mut d_n1 = vec![vec![0.0_f64; h_dim]; seq_len];
        nf4_matvec_t_seq_f64(&d_q, &layer.q_proj, &mut d_n1, false);
        nf4_matvec_t_seq_f64(&d_k, &layer.k_proj, &mut d_n1, true);
        nf4_matvec_t_seq_f64(&d_v, &layer.v_proj, &mut d_n1, true);
        let mut d_x_prev = vec![vec![0.0_f64; h_dim]; seq_len];
        for t in 0..seq_len {
            if let Some(&tidx) = target_map.get(&(l, "q_proj")) {
                let (ref mut ga, ref mut gb) = grads[tidx];
                add_lora_bwd(&c.n1[t], &d_q[t], &targets[tidx], ga, gb, &mut d_n1[t]);
            }
            if let Some(&tidx) = target_map.get(&(l, "k_proj")) {
                let (ref mut ga, ref mut gb) = grads[tidx];
                add_lora_bwd(&c.n1[t], &d_k[t], &targets[tidx], ga, gb, &mut d_n1[t]);
            }
            if let Some(&tidx) = target_map.get(&(l, "v_proj")) {
                let (ref mut ga, ref mut gb) = grads[tidx];
                add_lora_bwd(&c.n1[t], &d_v[t], &targets[tidx], ga, gb, &mut d_n1[t]);
            }
            rmsnorm_bwd_f64(
                &c.x_in[t],
                &layer.attn_norm_w,
                c.r1[t],
                &d_n1[t],
                &mut d_x_prev[t],
            );
            for j in 0..h_dim {
                d_x_prev[t][j] += d_x_mid[t][j];
            }
        }
        d_x = d_x_prev;
    }

    Ok((total_loss * inv_sup, grads))
}

fn add_lora_fwd(x: &[f64], t: &MultiLayerLoraTarget, out: &mut [f64]) {
    let r = t.rank;
    let s = f64::from(t.scaling);
    let mut mid = vec![0.0_f64; r];
    for (i, &xi) in x.iter().take(t.in_features).enumerate() {
        let a_row = &t.lora_a[i * r..(i + 1) * r];
        for k in 0..r {
            mid[k] += xi * f64::from(a_row[k]);
        }
    }
    for (o, dst) in out.iter_mut().take(t.out_features).enumerate() {
        let mut acc = 0.0_f64;
        for (k, &mk) in mid.iter().enumerate() {
            acc += mk * f64::from(t.lora_b[k * t.out_features + o]);
        }
        *dst += s * acc;
    }
}

fn add_lora_bwd(
    x: &[f64],
    dy: &[f64],
    t: &MultiLayerLoraTarget,
    ga: &mut [f32],
    gb: &mut [f32],
    dx: &mut [f64],
) {
    let r = t.rank;
    let s = f64::from(t.scaling);
    let mut xa = vec![0.0_f64; r];
    for (i, &xi) in x.iter().take(t.in_features).enumerate() {
        let a_row = &t.lora_a[i * r..(i + 1) * r];
        for k in 0..r {
            xa[k] += xi * f64::from(a_row[k]);
        }
    }
    let mut dy_bt = vec![0.0_f64; r];
    for k in 0..r {
        let b_row = &t.lora_b[k * t.out_features..(k + 1) * t.out_features];
        let gb_row = &mut gb[k * t.out_features..(k + 1) * t.out_features];
        let mut acc = 0.0_f64;
        for (o, (&dyo, &bo)) in dy.iter().zip(b_row.iter()).enumerate() {
            gb_row[o] += (s * xa[k] * dyo) as f32;
            acc += dyo * f64::from(bo);
        }
        dy_bt[k] = s * acc;
    }
    for (i, &xi) in x.iter().take(t.in_features).enumerate() {
        let ga_row = &mut ga[i * r..(i + 1) * r];
        let a_row = &t.lora_a[i * r..(i + 1) * r];
        let mut dxi = 0.0_f64;
        for k in 0..r {
            ga_row[k] += (xi * dy_bt[k]) as f32;
            dxi += dy_bt[k] * f64::from(a_row[k]);
        }
        dx[i] += dxi;
    }
}

fn rmsnorm_fwd_f64(x: &[f64], gamma: &[f32], eps: f32, out: &mut [f64]) -> f64 {
    let ss: f64 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0_f64 / (ss / (x.len() as f64) + f64::from(eps)).sqrt();
    for ((dst, &xi), &g) in out.iter_mut().zip(x.iter()).zip(gamma.iter()) {
        *dst = xi * inv_rms * f64::from(g);
    }
    inv_rms
}

fn rmsnorm_bwd_f64(x: &[f64], gamma: &[f32], inv_rms: f64, dy: &[f64], dx: &mut [f64]) {
    let n = x.len() as f64;
    let dot: f64 = dy
        .iter()
        .zip(gamma.iter())
        .zip(x.iter())
        .map(|((&g_y, &gm), &xi)| g_y * f64::from(gm) * xi)
        .sum();
    let coeff = (inv_rms * inv_rms * inv_rms) * dot / n;
    for (((dst, &xi), &gm), &g_y) in dx.iter_mut().zip(x.iter()).zip(gamma.iter()).zip(dy.iter()) {
        *dst = g_y * f64::from(gm) * inv_rms - xi * coeff;
    }
}

fn matvec_f64(x: &[f64], w: &[f32], in_d: usize, out_d: usize, out: &mut [f64]) {
    out.fill(0.0);
    for (i, &xi) in x.iter().take(in_d).enumerate() {
        let row = &w[i * out_d..(i + 1) * out_d];
        for (dst, &wv) in out.iter_mut().zip(row.iter()) {
            *dst += xi * f64::from(wv);
        }
    }
}

fn matvec_t_f64(y: &[f64], w: &[f32], in_d: usize, out_d: usize, out: &mut [f64]) {
    for (i, dst) in out.iter_mut().take(in_d).enumerate() {
        let row = &w[i * out_d..(i + 1) * out_d];
        let mut acc = 0.0_f64;
        for (&yi, &wv) in y.iter().zip(row.iter()) {
            acc += yi * f64::from(wv);
        }
        *dst = acc;
    }
}

fn matvec_t_add_f64(y: &[f64], w: &[f32], in_d: usize, out_d: usize, out: &mut [f64]) {
    for (i, dst) in out.iter_mut().take(in_d).enumerate() {
        let row = &w[i * out_d..(i + 1) * out_d];
        let mut acc = 0.0_f64;
        for (&yi, &wv) in y.iter().zip(row.iter()) {
            acc += yi * f64::from(wv);
        }
        *dst += acc;
    }
}

fn apply_rope_token_f64(
    vec: &mut [f64],
    pos: usize,
    num_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    is_backward: bool,
) {
    let half = head_dim / 2;
    let theta = f64::from(rope_theta);
    for h in 0..num_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0_f64 / theta.powf((2 * i) as f64 / (head_dim as f64));
            let (s, c) = ((pos as f64) * freq).sin_cos();
            let x0 = vec[base + i];
            let x1 = vec[base + half + i];
            if is_backward {
                vec[base + i] = x0 * c + x1 * s;
                vec[base + half + i] = x1 * c - x0 * s;
            } else {
                vec[base + i] = x0 * c - x1 * s;
                vec[base + half + i] = x1 * c + x0 * s;
            }
        }
    }
}
