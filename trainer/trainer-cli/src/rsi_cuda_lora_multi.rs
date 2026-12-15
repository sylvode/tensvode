//! Post-Training v2.1 PT-04 / PT-05 / PT-06: Full-Layer & All-Projection CUDA Multi-Layer LoRA
//! (`tv-lora-v2`) driver with GPU Activation Checkpointing (`--grad-checkpoint`).
//!
//! Supports arbitrary layer ranges (`--layers last-N|all`), any subset of all 7 GQA/FFN
//! projections (`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`), exact chain-rule
//! backward through RMSNorm, Q/K/V (+ optional biases), RoPE forward/inverse-rotation backward,
//! deterministic causal GQA, SwiGLU FFN, final RMSNorm, LM head, masked chunked CE, GPU FP32
//! AdamW, `N09` finiteness guards, and deterministic `TVCKPT17` save/resume.

use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};

use crate::rsi_lora_multi::{MultiLayerLoraConfig, MultiLayerLoraReport, MultiLayerLoraScope};

pub fn run_cuda_multilayer_lora_training(
    model_dir: &Path,
    dataset_path: &Path,
    manifest_path: Option<&Path>,
    out_dir: &Path,
    cfg: &MultiLayerLoraConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<MultiLayerLoraReport> {
    run_cuda_multilayer_lora_training_with_scope(
        model_dir,
        dataset_path,
        manifest_path,
        out_dir,
        cfg,
        &MultiLayerLoraScope::default(),
        resume_ckpt,
        save_ckpt,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "cuda")]
pub fn run_cuda_multilayer_lora_training_with_scope(
    model_dir: &Path,
    dataset_path: &Path,
    manifest_path: Option<&Path>,
    out_dir: &Path,
    cfg: &MultiLayerLoraConfig,
    scope: &MultiLayerLoraScope,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<MultiLayerLoraReport> {
    use std::collections::BTreeMap;

    use tensvode_backend_core::{ComputeBackend, ExecutionContext};
    use tensvode_core_traits::Tokenizer;
    use tensvode_core_types::TokenId;
    use tensvode_cuda_core::{CudaBaseMatrix, CudaTrainPrecision, CudaTrainQloraExt};
    use tensvode_engine_sdk::{
        MultiLoraAdapterBundle, MultiLoraTargetEntry, compute_model_identity_receipt,
        load_local_model_engine,
    };
    use tensvode_finetune_qlora::FrozenNf4BaseMatrix;
    use tensvode_loader_tokenizer::HfJsonTokenizer;
    use tensvode_optimizer_state::ParamMomentState;

    use crate::rsi_cuda_lora::{
        load_lora_resume_checkpoint_bound, save_lora_resume_checkpoint_bound,
    };
    use crate::rsi_data::ingest_prx_trajectory_jsonl;
    use crate::rsi_lora_multi::{
        MultiLayerLoraTarget, TV_LORA_V2_SCHEMA, TargetUpdateStat, build_multilayer_lora_binding,
    };
    use crate::rsi_post_train::DeterministicParamRegistry;
    use crate::rsi_sft::{build_prx_assistant_sft_mask, l2_diff};

    if cfg.rank == 0 || cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err(CoreError::Config(
            "CUDA multi-layer LoRA requires rank >= 1, steps >= 1, finite lr > 0",
        ));
    }

    let handle = tensvode_cuda_core::CudaBackendHandle::new_sm80();
    let mut sess = handle.create_train_backward_session()?;
    let precision = CudaTrainPrecision::parse_str(if cfg.precision.is_empty() {
        "fp32"
    } else {
        &cfg.precision
    })?;
    let qlora_ext = CudaTrainQloraExt::new(&sess)?;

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
        "hf-cuda-lora-multi-train",
        None,
        Some(&cfg.run_id),
    )?;
    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    if model.gqa_blocks.is_empty() {
        return Err(CoreError::Config(
            "PT-04 CUDA multi-layer LoRA requires >= 1 physical GQA layer",
        ));
    }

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
            "CUDA multi-layer LoRA dataset produced zero supervised tokens",
        ));
    }

    let num_layers = model.gqa_blocks.len();
    let start_layer = scope.resolve_start_layer(num_layers);
    let num_active = num_layers - start_layer;
    let use_grad_ckpt = scope.grad_checkpoint || num_active > 2;
    let h_dim = model.config.hidden_dim;
    let v_dim = model.config.vocab_size;
    let num_q = model.config.num_q_heads;
    let num_kv = model.config.num_kv_heads;
    let head_dim = model.config.head_dim;
    let q_dim = num_q * head_dim;
    let kv_dim = num_kv * head_dim;
    let f_dim = model.gqa_blocks[start_layer].3.gate_proj.out_features;
    let rank = cfg.rank;
    let scaling = cfg.alpha / (rank as f32);

    // Precompute frozen prefix hidden states entering `start_layer` ONCE per sample.
    let cpu_be: Box<dyn ComputeBackend> = {
        #[cfg(feature = "cpu")]
        {
            Box::new(tensvode_cpu_core::CpuBackend::new(4))
        }
        #[cfg(not(feature = "cpu"))]
        {
            Box::new(tensvode_engine_sdk::PortableScalarBackend::new())
        }
    };
    let mut ctx = ExecutionContext::eager();
    let mut prefix_hiddens: Vec<(Vec<f32>, Vec<i32>, usize)> = Vec::with_capacity(masked.len());
    let mut max_seq = 1_usize;
    for sample in &masked {
        let seq_len = sample.input_ids.len();
        max_seq = max_seq.max(seq_len);
        let toks: Vec<TokenId> = sample.input_ids.iter().map(|&id| TokenId(id)).collect();
        let mut x = model.embedding.forward(&toks)?;
        for (n1, attn, n2, ffn) in &model.gqa_blocks[..start_layer] {
            let normed = n1.forward(&x, cpu_be.as_ref(), &mut ctx)?;
            let (attn_out, _, _) = attn.forward_with_kv(
                &normed,
                seq_len,
                0,
                &[],
                &[],
                true,
                cpu_be.as_ref(),
                &mut ctx,
            )?;
            for (dst, &a) in x.iter_mut().zip(attn_out.iter()) {
                *dst += a;
            }
            let normed2 = n2.forward(&x, cpu_be.as_ref(), &mut ctx)?;
            let ffn_out = ffn.forward(&normed2, seq_len, cpu_be.as_ref(), &mut ctx)?;
            for (dst, &f) in x.iter_mut().zip(ffn_out.iter()) {
                *dst += f;
            }
        }
        let tgts_i32: Vec<i32> = sample
            .target_ids
            .iter()
            .map(|opt| opt.map_or(-1_i32, |v| v as i32))
            .collect();
        prefix_hiddens.push((x, tgts_i32, sample.supervised_tokens));
    }

    // Build deterministic target registry across `start_layer..num_layers` & `scope.target_projs`.
    let mut targets: Vec<MultiLayerLoraTarget> = Vec::new();
    let mut reg_keys: Vec<String> = Vec::new();
    let mut rng_state = cfg.seed ^ 0x5456_4D4C_4F52_4132_u64;
    let mut next_a = |in_f: usize, r: usize| -> Vec<f32> {
        let bound = 1.0_f32 / (in_f.max(1) as f32).sqrt();
        let mut v = vec![0.0_f32; in_f * r];
        for slot in &mut v {
            rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = (((z ^ (z >> 31)) >> 40) as f32) / ((1_u32 << 24) as f32);
            *slot = (u * 2.0 - 1.0) * bound;
        }
        v
    };

    for (l, (_, gqa, _, ffn)) in model
        .gqa_blocks
        .iter()
        .enumerate()
        .take(num_layers)
        .skip(start_layer)
    {
        for proj in &scope.target_projs {
            let (in_f, out_f) = match proj.as_str() {
                "q_proj" => (gqa.q_proj.in_features, gqa.q_proj.out_features),
                "k_proj" => (gqa.k_proj.in_features, gqa.k_proj.out_features),
                "v_proj" => (gqa.v_proj.in_features, gqa.v_proj.out_features),
                "o_proj" => (gqa.o_proj.in_features, gqa.o_proj.out_features),
                "gate_proj" => (ffn.gate_proj.in_features, ffn.gate_proj.out_features),
                "up_proj" => (ffn.up_proj.in_features, ffn.up_proj.out_features),
                "down_proj" => (ffn.down_proj.in_features, ffn.down_proj.out_features),
                _ => {
                    return Err(CoreError::Config(
                        "unsupported projection in CUDA MultiLayerLoraScope",
                    ));
                }
            };
            let ckey = format!("gqa_blocks.{l}.{proj}");
            reg_keys.push(format!("{ckey}.lora_a"));
            reg_keys.push(format!("{ckey}.lora_b"));
            targets.push(MultiLayerLoraTarget {
                layer_idx: l,
                proj_name: proj.clone(),
                canonical_key: ckey,
                in_features: in_f,
                out_features: out_f,
                rank,
                alpha: cfg.alpha,
                scaling,
                lora_a: next_a(in_f, rank),
                lora_b: vec![0.0_f32; rank * out_f],
            });
        }
    }

    let registry = DeterministicParamRegistry::from_canonical_keys(&reg_keys);
    let ckpt_binding = build_multilayer_lora_binding(cfg, &registry, &targets);

    struct InitTargetMoments {
        ma: Vec<f32>,
        va: Vec<f32>,
        mb: Vec<f32>,
        vb: Vec<f32>,
    }
    let mut init_moments: Vec<InitTargetMoments> = targets
        .iter()
        .map(|t| InitTargetMoments {
            ma: vec![0.0_f32; t.lora_a.len()],
            va: vec![0.0_f32; t.lora_a.len()],
            mb: vec![0.0_f32; t.lora_b.len()],
            vb: vec![0.0_f32; t.lora_b.len()],
        })
        .collect();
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
        for (idx, t) in targets.iter_mut().enumerate() {
            let pid_a = registry.key_to_id[&format!("{}.lora_a", t.canonical_key)];
            let pid_b = registry.key_to_id[&format!("{}.lora_b", t.canonical_key)];
            let aw =
                loaded
                    .inner
                    .master_weights
                    .get(&pid_a)
                    .ok_or(CoreError::ArtifactCorrupted(
                        "missing multi-LoRA A in CUDA ckpt",
                    ))?;
            let bw =
                loaded
                    .inner
                    .master_weights
                    .get(&pid_b)
                    .ok_or(CoreError::ArtifactCorrupted(
                        "missing multi-LoRA B in CUDA ckpt",
                    ))?;
            t.lora_a.clone_from(aw);
            t.lora_b.clone_from(bw);
            if let Some(m) = loaded.inner.optimizer.moments.get(&pid_a) {
                init_moments[idx].ma.copy_from_slice(&m.exp_avg);
                init_moments[idx].va.copy_from_slice(&m.exp_avg_sq);
            }
            if let Some(m) = loaded.inner.optimizer.moments.get(&pid_b) {
                init_moments[idx].mb.copy_from_slice(&m.exp_avg);
                init_moments[idx].vb.copy_from_slice(&m.exp_avg_sq);
            }
        }
    }
    let start_step = global_step;

    let mut target_lookup: BTreeMap<(usize, &str), usize> = BTreeMap::new();
    for (idx, t) in targets.iter().enumerate() {
        target_lookup.insert((t.layer_idx - start_layer, t.proj_name.as_str()), idx);
    }

    let init_weights: Vec<(Vec<f32>, Vec<f32>)> = targets
        .iter()
        .map(|t| (t.lora_a.clone(), t.lora_b.clone()))
        .collect();

    struct LayerGpuWeights {
        d_anorm: u64,
        anorm_eps: f32,
        d_wq: CudaBaseMatrix,
        d_wk: CudaBaseMatrix,
        d_wv: CudaBaseMatrix,
        d_wo: CudaBaseMatrix,
        d_bq: u64,
        d_bk: u64,
        d_bv: u64,
        rope_theta: f32,
        d_fnorm: u64,
        fnorm_eps: f32,
        d_wgate: CudaBaseMatrix,
        d_wup: CudaBaseMatrix,
        d_wdown: CudaBaseMatrix,
    }
    struct LayerGpuCache {
        d_n1: u64,
        d_r1: u64,
        d_q: u64,
        d_k: u64,
        d_v: u64,
        d_lse: u64,
        d_attn_ctx: u64,
        d_x_mid: u64,
        d_n2: u64,
        d_r2: u64,
        d_gate: u64,
        d_up: u64,
        d_act: u64,
    }
    struct TargetGpuState {
        d_a: u64,
        d_b: u64,
        d_ga: u64,
        d_gb: u64,
        d_ma: u64,
        d_va: u64,
        d_mb: u64,
        d_vb: u64,
        in_features: usize,
        out_features: usize,
    }

    let mut base_weight_bytes = 0_usize;
    let mut fp32_equiv_base_bytes = 0_usize;
    let upload_base = |sess: &mut tensvode_cuda_core::CudaTrainBackwardSession,
                       w: &[f32],
                       in_f: usize,
                       out_f: usize,
                       bw_bytes: &mut usize,
                       fp32_bytes: &mut usize|
     -> CoreResult<CudaBaseMatrix> {
        *fp32_bytes += w.len() * 4;
        let (m, b) = if precision == CudaTrainPrecision::Nf4 {
            let q = FrozenNf4BaseMatrix::quantize_from_f32(w, in_f, out_f, 32)?;
            CudaTrainQloraExt::upload_nf4_base_matrix(
                sess,
                &q.packed_nibbles,
                &q.quant_block_scales,
                q.super_scale,
                q.block_size,
            )?
        } else {
            CudaTrainQloraExt::upload_dense_base_matrix(sess, w, precision)?
        };
        *bw_bytes += b;
        Ok(m)
    };
    let mut layer_weights = Vec::with_capacity(num_active);
    for (anorm, gqa, fnorm, ffn) in model.gqa_blocks.iter().take(num_layers).skip(start_layer) {
        let d_anorm = sess.alloc_managed(anorm.weight.len() * 4)?;
        sess.upload_f32(d_anorm, &anorm.weight)?;
        let d_wq = upload_base(
            &mut sess,
            &gqa.q_proj.weight,
            gqa.q_proj.in_features,
            gqa.q_proj.out_features,
            &mut base_weight_bytes,
            &mut fp32_equiv_base_bytes,
        )?;
        let d_wk = upload_base(
            &mut sess,
            &gqa.k_proj.weight,
            gqa.k_proj.in_features,
            gqa.k_proj.out_features,
            &mut base_weight_bytes,
            &mut fp32_equiv_base_bytes,
        )?;
        let d_wv = upload_base(
            &mut sess,
            &gqa.v_proj.weight,
            gqa.v_proj.in_features,
            gqa.v_proj.out_features,
            &mut base_weight_bytes,
            &mut fp32_equiv_base_bytes,
        )?;
        let d_wo = upload_base(
            &mut sess,
            &gqa.o_proj.weight,
            gqa.o_proj.in_features,
            gqa.o_proj.out_features,
            &mut base_weight_bytes,
            &mut fp32_equiv_base_bytes,
        )?;
        let d_fnorm = sess.alloc_managed(fnorm.weight.len() * 4)?;
        sess.upload_f32(d_fnorm, &fnorm.weight)?;
        let d_wgate = upload_base(
            &mut sess,
            &ffn.gate_proj.weight,
            ffn.gate_proj.in_features,
            ffn.gate_proj.out_features,
            &mut base_weight_bytes,
            &mut fp32_equiv_base_bytes,
        )?;
        let d_wup = upload_base(
            &mut sess,
            &ffn.up_proj.weight,
            ffn.up_proj.in_features,
            ffn.up_proj.out_features,
            &mut base_weight_bytes,
            &mut fp32_equiv_base_bytes,
        )?;
        let d_wdown = upload_base(
            &mut sess,
            &ffn.down_proj.weight,
            ffn.down_proj.in_features,
            ffn.down_proj.out_features,
            &mut base_weight_bytes,
            &mut fp32_equiv_base_bytes,
        )?;
        let d_bq = if let Some(b) = &gqa.q_bias {
            let p = sess.alloc_managed(b.len() * 4)?;
            sess.upload_f32(p, b)?;
            p
        } else {
            0
        };
        let d_bk = if let Some(b) = &gqa.k_bias {
            let p = sess.alloc_managed(b.len() * 4)?;
            sess.upload_f32(p, b)?;
            p
        } else {
            0
        };
        let d_bv = if let Some(b) = &gqa.v_bias {
            let p = sess.alloc_managed(b.len() * 4)?;
            sess.upload_f32(p, b)?;
            p
        } else {
            0
        };
        layer_weights.push(LayerGpuWeights {
            d_anorm,
            anorm_eps: anorm.eps,
            d_wq,
            d_wk,
            d_wv,
            d_wo,
            d_bq,
            d_bk,
            d_bv,
            rope_theta: gqa.rope_theta,
            d_fnorm,
            fnorm_eps: fnorm.eps,
            d_wgate,
            d_wup,
            d_wdown,
        });
    }

    // Boundary activations `d_boundaries[0..=num_active]` (`[max_seq, h_dim]` each).
    // When activation checkpointing is active, only ONE shared `LayerGpuCache` is allocated!
    let mut d_boundaries = Vec::with_capacity(num_active + 1);
    for _ in 0..=num_active {
        d_boundaries.push(sess.alloc_managed(max_seq * h_dim * 4)?);
    }
    let cache_slots = if use_grad_ckpt { 1 } else { num_active };
    let mut layer_caches = Vec::with_capacity(cache_slots);
    for _ in 0..cache_slots {
        layer_caches.push(LayerGpuCache {
            d_n1: sess.alloc_managed(max_seq * h_dim * 4)?,
            d_r1: sess.alloc_managed(max_seq * 4)?,
            d_q: sess.alloc_managed(max_seq * q_dim * 4)?,
            d_k: sess.alloc_managed(max_seq * kv_dim * 4)?,
            d_v: sess.alloc_managed(max_seq * kv_dim * 4)?,
            d_lse: sess.alloc_managed(num_q * max_seq * 4)?,
            d_attn_ctx: sess.alloc_managed(max_seq * q_dim * 4)?,
            d_x_mid: sess.alloc_managed(max_seq * h_dim * 4)?,
            d_n2: sess.alloc_managed(max_seq * h_dim * 4)?,
            d_r2: sess.alloc_managed(max_seq * 4)?,
            d_gate: sess.alloc_managed(max_seq * f_dim * 4)?,
            d_up: sess.alloc_managed(max_seq * f_dim * 4)?,
            d_act: sess.alloc_managed(max_seq * f_dim * 4)?,
        });
    }

    let d_ones = sess.alloc_managed(max_seq * 4)?;
    sess.upload_f32(d_ones, &vec![1.0_f32; max_seq])?;

    let d_gf = sess.alloc_managed(model.final_norm.weight.len() * 4)?;
    let d_wlm = sess.alloc_managed(model.heads.lm_head.weight.len() * 4)?;
    sess.upload_f32(d_gf, &model.final_norm.weight)?;
    sess.upload_f32(d_wlm, &model.heads.lm_head.weight)?;

    let mut gpu_targets = Vec::with_capacity(targets.len());
    for (idx, t) in targets.iter().enumerate() {
        let d_a = sess.alloc_managed(t.lora_a.len() * 4)?;
        let d_b = sess.alloc_managed(t.lora_b.len() * 4)?;
        let d_ga = sess.alloc_managed(t.lora_a.len() * 4)?;
        let d_gb = sess.alloc_managed(t.lora_b.len() * 4)?;
        let d_ma = sess.alloc_managed(t.lora_a.len() * 4)?;
        let d_va = sess.alloc_managed(t.lora_a.len() * 4)?;
        let d_mb = sess.alloc_managed(t.lora_b.len() * 4)?;
        let d_vb = sess.alloc_managed(t.lora_b.len() * 4)?;
        sess.upload_f32(d_a, &t.lora_a)?;
        sess.upload_f32(d_b, &t.lora_b)?;
        sess.upload_f32(d_ma, &init_moments[idx].ma)?;
        sess.upload_f32(d_va, &init_moments[idx].va)?;
        sess.upload_f32(d_mb, &init_moments[idx].mb)?;
        sess.upload_f32(d_vb, &init_moments[idx].vb)?;
        gpu_targets.push(TargetGpuState {
            d_a,
            d_b,
            d_ga,
            d_gb,
            d_ma,
            d_va,
            d_mb,
            d_vb,
            in_features: t.in_features,
            out_features: t.out_features,
        });
    }

    // P1-1: Chunk LM-head logits + grad_logits to <= 128 MiB and keep attention scratch O(H * S).
    const LM_HEAD_VRAM_BUDGET_BYTES: usize = 128 * 1024 * 1024;
    let ce_chunk_tokens = (LM_HEAD_VRAM_BUDGET_BYTES / (2 * v_dim.max(1) * 4))
        .max(1)
        .min(max_seq);

    // Shared backward scratch buffers on GPU.
    let d_tgts = sess.alloc_managed(max_seq * 4)?;
    let d_fh = sess.alloc_managed(max_seq * h_dim * 4)?;
    let d_rf = sess.alloc_managed(max_seq * 4)?;
    let d_logits = sess.alloc_managed(ce_chunk_tokens * v_dim * 4)?;
    let d_dlogits = sess.alloc_managed(ce_chunk_tokens * v_dim * 4)?;
    let d_row_losses = sess.alloc_managed(ce_chunk_tokens * 4)?;
    let d_dfh = sess.alloc_managed(max_seq * h_dim * 4)?;
    let d_dx = sess.alloc_managed(max_seq * h_dim * 4)?;
    let d_dact = sess.alloc_managed(max_seq * f_dim * 4)?;
    let d_dgate = sess.alloc_managed(max_seq * f_dim * 4)?;
    let d_dup = sess.alloc_managed(max_seq * f_dim * 4)?;
    let d_dn2 = sess.alloc_managed(max_seq * h_dim * 4)?;
    let d_tmp_h = sess.alloc_managed(max_seq * h_dim * 4)?;
    let d_dx_mid = sess.alloc_managed(max_seq * h_dim * 4)?;
    let d_dattn_ctx = sess.alloc_managed(max_seq * q_dim * 4)?;
    let d_delta = sess.alloc_managed(num_q * max_seq * 4)?;
    let d_dq = sess.alloc_managed(max_seq * q_dim * 4)?;
    let d_dk = sess.alloc_managed(max_seq * kv_dim * 4)?;
    let d_dv = sess.alloc_managed(max_seq * kv_dim * 4)?;
    let d_dn1 = sess.alloc_managed(max_seq * h_dim * 4)?;
    let d_dx_prev = sess.alloc_managed(max_seq * h_dim * 4)?;
    // TV-14: Batched low-rank intermediate buffer `[max_seq, rank]` so `X @ A` and `G @ B^T` are
    // computed ONCE per batch across 16x16 tiled GEMMs instead of recomputed per output column!
    let d_lora_mid = sess.alloc_managed(max_seq * rank * 4)?;

    let attn_workspace_bytes = (cache_slots + 1) * num_q * max_seq * 4;
    let peak_vram_alloc_bytes = sess.allocated_vram_bytes();
    let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();
    let mut host_losses = vec![0.0_f32; ce_chunk_tokens];

    // Helper: runs one GQA+FFN layer forward on GPU (`d_x_in -> d_x_out`), populating `lc`.
    let forward_layer_gpu = |sess: &tensvode_cuda_core::CudaTrainBackwardSession,
                             li: usize,
                             seq_len: usize,
                             d_x_in: u64,
                             d_x_out: u64,
                             lc: &LayerGpuCache|
     -> CoreResult<()> {
        let lw = &layer_weights[li];
        sess.launch_rmsnorm_fwd(
            d_x_in,
            lw.d_anorm,
            lc.d_n1,
            lc.d_r1,
            seq_len as u32,
            h_dim as u32,
            lw.anorm_eps,
        )?;
        // Q/K/V (+ optional LoRA + optional row bias)
        for (proj, d_w, d_b, d_out, out_d) in [
            ("q_proj", lw.d_wq, lw.d_bq, lc.d_q, q_dim),
            ("k_proj", lw.d_wk, lw.d_bk, lc.d_k, kv_dim),
            ("v_proj", lw.d_wv, lw.d_bv, lc.d_v, kv_dim),
        ] {
            if let Some(&tidx) = target_lookup.get(&(li, proj)) {
                let gt = &gpu_targets[tidx];
                qlora_ext.launch_lora_fwd_batched_base(
                    sess,
                    lc.d_n1,
                    d_w,
                    gt.d_a,
                    gt.d_b,
                    d_lora_mid,
                    d_out,
                    seq_len as u32,
                    h_dim as u32,
                    out_d as u32,
                    rank as u32,
                    scaling,
                )?;
                if d_b != 0 {
                    sess.launch_matmul_f32(
                        d_ones,
                        d_b,
                        0,
                        d_out,
                        seq_len as u32,
                        1,
                        out_d as u32,
                        true,
                    )?;
                }
            } else {
                qlora_ext.launch_base_matmul_nn(
                    sess,
                    lc.d_n1,
                    d_w,
                    if precision == CudaTrainPrecision::Fp32 {
                        d_b
                    } else {
                        0
                    },
                    d_out,
                    seq_len as u32,
                    h_dim as u32,
                    out_d as u32,
                    false,
                )?;
                if d_b != 0 && precision != CudaTrainPrecision::Fp32 {
                    sess.launch_matmul_f32(
                        d_ones,
                        d_b,
                        0,
                        d_out,
                        seq_len as u32,
                        1,
                        out_d as u32,
                        true,
                    )?;
                }
            }
        }
        sess.launch_rope_f32(
            lc.d_q,
            lc.d_q,
            seq_len as u32,
            num_q as u32,
            head_dim as u32,
            lw.rope_theta,
            false,
        )?;
        sess.launch_rope_f32(
            lc.d_k,
            lc.d_k,
            seq_len as u32,
            num_kv as u32,
            head_dim as u32,
            lw.rope_theta,
            false,
        )?;
        sess.launch_gqa_flash_fwd(
            lc.d_q,
            lc.d_k,
            lc.d_v,
            lc.d_attn_ctx,
            lc.d_lse,
            seq_len as u32,
            num_q as u32,
            num_kv as u32,
            head_dim as u32,
            attn_scale,
        )?;
        if let Some(&tidx) = target_lookup.get(&(li, "o_proj")) {
            let gt = &gpu_targets[tidx];
            qlora_ext.launch_lora_fwd_batched_base(
                sess,
                lc.d_attn_ctx,
                lw.d_wo,
                gt.d_a,
                gt.d_b,
                d_lora_mid,
                lc.d_x_mid,
                seq_len as u32,
                q_dim as u32,
                h_dim as u32,
                rank as u32,
                scaling,
            )?;
        } else {
            qlora_ext.launch_base_matmul_nn(
                sess,
                lc.d_attn_ctx,
                lw.d_wo,
                0,
                lc.d_x_mid,
                seq_len as u32,
                q_dim as u32,
                h_dim as u32,
                false,
            )?;
        }
        sess.launch_vec_add_f32(lc.d_x_mid, d_x_in, lc.d_x_mid, (seq_len * h_dim) as u32)?;

        sess.launch_rmsnorm_fwd(
            lc.d_x_mid,
            lw.d_fnorm,
            lc.d_n2,
            lc.d_r2,
            seq_len as u32,
            h_dim as u32,
            lw.fnorm_eps,
        )?;
        for (proj, d_w, d_out) in [
            ("gate_proj", lw.d_wgate, lc.d_gate),
            ("up_proj", lw.d_wup, lc.d_up),
        ] {
            if let Some(&tidx) = target_lookup.get(&(li, proj)) {
                let gt = &gpu_targets[tidx];
                qlora_ext.launch_lora_fwd_batched_base(
                    sess,
                    lc.d_n2,
                    d_w,
                    gt.d_a,
                    gt.d_b,
                    d_lora_mid,
                    d_out,
                    seq_len as u32,
                    h_dim as u32,
                    f_dim as u32,
                    rank as u32,
                    scaling,
                )?;
            } else {
                qlora_ext.launch_base_matmul_nn(
                    sess,
                    lc.d_n2,
                    d_w,
                    0,
                    d_out,
                    seq_len as u32,
                    h_dim as u32,
                    f_dim as u32,
                    false,
                )?;
            }
        }
        sess.launch_swiglu_fwd(lc.d_gate, lc.d_up, lc.d_act, (seq_len * f_dim) as u32)?;
        if let Some(&tidx) = target_lookup.get(&(li, "down_proj")) {
            let gt = &gpu_targets[tidx];
            qlora_ext.launch_lora_fwd_batched_base(
                sess,
                lc.d_act,
                lw.d_wdown,
                gt.d_a,
                gt.d_b,
                d_lora_mid,
                d_x_out,
                seq_len as u32,
                f_dim as u32,
                h_dim as u32,
                rank as u32,
                scaling,
            )?;
        } else {
            qlora_ext.launch_base_matmul_nn(
                sess,
                lc.d_act,
                lw.d_wdown,
                0,
                d_x_out,
                seq_len as u32,
                f_dim as u32,
                h_dim as u32,
                false,
            )?;
        }
        sess.launch_vec_add_f32(d_x_out, lc.d_x_mid, d_x_out, (seq_len * h_dim) as u32)
    };

    let run_sample_gpu = |sess: &tensvode_cuda_core::CudaTrainBackwardSession,
                          x0: &[f32],
                          tgts_i32: &[i32],
                          sup_cnt: usize,
                          do_backward: bool,
                          host_losses: &mut [f32]|
     -> CoreResult<f64> {
        let seq_len = tgts_i32.len();
        let inv_sup = 1.0_f32 / (sup_cnt.max(1) as f32);
        sess.upload_f32(d_boundaries[0], x0)?;
        sess.upload_i32(d_tgts, tgts_i32)?;

        for li in 0..num_active {
            let cache_idx = if use_grad_ckpt { 0 } else { li };
            forward_layer_gpu(
                sess,
                li,
                seq_len,
                d_boundaries[li],
                d_boundaries[li + 1],
                &layer_caches[cache_idx],
            )?;
        }

        let top_out = d_boundaries[num_active];
        sess.launch_rmsnorm_fwd(
            top_out,
            d_gf,
            d_fh,
            d_rf,
            seq_len as u32,
            h_dim as u32,
            model.final_norm.eps,
        )?;
        let mut loss = 0.0_f64;
        let mut off = 0_usize;
        while off < seq_len {
            let chunk = (seq_len - off).min(ce_chunk_tokens);
            let fh_off = d_fh + ((off * h_dim * 4) as u64);
            let tgts_off = d_tgts + ((off * 4) as u64);
            let dfh_off = d_dfh + ((off * h_dim * 4) as u64);
            sess.launch_matmul_f32(
                fh_off,
                d_wlm,
                0,
                d_logits,
                chunk as u32,
                h_dim as u32,
                v_dim as u32,
                false,
            )?;
            sess.launch_chunked_ce_fwd_bwd(
                d_logits,
                tgts_off,
                d_dlogits,
                d_row_losses,
                chunk as u32,
                v_dim as u32,
                inv_sup,
            )?;
            sess.download_f32(d_row_losses, &mut host_losses[..chunk])?;
            for &v in &host_losses[..chunk] {
                loss += f64::from(v);
            }
            if do_backward {
                sess.launch_matmul_nt_f32(
                    d_dlogits,
                    d_wlm,
                    dfh_off,
                    chunk as u32,
                    h_dim as u32,
                    v_dim as u32,
                    false,
                )?;
            }
            off += chunk;
        }
        if !loss.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite CUDA multi-layer LoRA loss (N09 aborted)",
            ));
        }
        if !do_backward {
            return Ok(loss);
        }

        sess.launch_rmsnorm_bwd(
            top_out,
            d_gf,
            d_rf,
            d_dfh,
            d_dx,
            seq_len as u32,
            h_dim as u32,
        )?;

        for gt in &gpu_targets {
            sess.zero_device_f32(gt.d_ga, gt.in_features * rank)?;
            sess.zero_device_f32(gt.d_gb, rank * gt.out_features)?;
        }

        for li in (0..num_active).rev() {
            let lw = &layer_weights[li];
            let cache_idx = if use_grad_ckpt { 0 } else { li };
            let lc = &layer_caches[cache_idx];
            if use_grad_ckpt {
                // Recompute layer `li` local activations from saved boundary `d_boundaries[li]`.
                forward_layer_gpu(
                    sess,
                    li,
                    seq_len,
                    d_boundaries[li],
                    d_boundaries[li + 1],
                    lc,
                )?;
            }

            // 1. down_proj (+ optional LoRA) -> SwiGLU -> gate_proj/up_proj (+ optional LoRA) -> RMSNorm2 + residual.
            if let Some(&tidx) = target_lookup.get(&(li, "down_proj")) {
                let gt = &gpu_targets[tidx];
                qlora_ext.launch_lora_bwd_batched_base(
                    sess,
                    lc.d_act,
                    lw.d_wdown,
                    gt.d_a,
                    gt.d_b,
                    d_dx,
                    d_lora_mid,
                    gt.d_ga,
                    gt.d_gb,
                    d_dact,
                    seq_len as u32,
                    f_dim as u32,
                    h_dim as u32,
                    rank as u32,
                    scaling,
                )?;
            } else {
                qlora_ext.launch_base_matmul_nt(
                    sess,
                    d_dx,
                    lw.d_wdown,
                    d_dact,
                    seq_len as u32,
                    f_dim as u32,
                    h_dim as u32,
                    false,
                )?;
            }
            sess.launch_swiglu_bwd(
                lc.d_gate,
                lc.d_up,
                d_dact,
                d_dgate,
                d_dup,
                (seq_len * f_dim) as u32,
            )?;

            if let Some(&tidx) = target_lookup.get(&(li, "gate_proj")) {
                let gt = &gpu_targets[tidx];
                qlora_ext.launch_lora_bwd_batched_base(
                    sess,
                    lc.d_n2,
                    lw.d_wgate,
                    gt.d_a,
                    gt.d_b,
                    d_dgate,
                    d_lora_mid,
                    gt.d_ga,
                    gt.d_gb,
                    d_dn2,
                    seq_len as u32,
                    h_dim as u32,
                    f_dim as u32,
                    rank as u32,
                    scaling,
                )?;
            } else {
                qlora_ext.launch_base_matmul_nt(
                    sess,
                    d_dgate,
                    lw.d_wgate,
                    d_dn2,
                    seq_len as u32,
                    h_dim as u32,
                    f_dim as u32,
                    false,
                )?;
            }

            if let Some(&tidx) = target_lookup.get(&(li, "up_proj")) {
                let gt = &gpu_targets[tidx];
                qlora_ext.launch_lora_bwd_batched_base(
                    sess,
                    lc.d_n2,
                    lw.d_wup,
                    gt.d_a,
                    gt.d_b,
                    d_dup,
                    d_lora_mid,
                    gt.d_ga,
                    gt.d_gb,
                    d_tmp_h,
                    seq_len as u32,
                    h_dim as u32,
                    f_dim as u32,
                    rank as u32,
                    scaling,
                )?;
                sess.launch_vec_add_f32(d_dn2, d_tmp_h, d_dn2, (seq_len * h_dim) as u32)?;
            } else {
                qlora_ext.launch_base_matmul_nt(
                    sess,
                    d_dup,
                    lw.d_wup,
                    d_dn2,
                    seq_len as u32,
                    h_dim as u32,
                    f_dim as u32,
                    true,
                )?;
            }

            sess.launch_rmsnorm_bwd(
                lc.d_x_mid,
                lw.d_fnorm,
                lc.d_r2,
                d_dn2,
                d_dx_mid,
                seq_len as u32,
                h_dim as u32,
            )?;
            sess.launch_vec_add_f32(d_dx_mid, d_dx, d_dx_mid, (seq_len * h_dim) as u32)?;

            // 2. o_proj (+ optional LoRA).
            let need_qkv_here = li > 0
                || target_lookup.contains_key(&(li, "q_proj"))
                || target_lookup.contains_key(&(li, "k_proj"))
                || target_lookup.contains_key(&(li, "v_proj"));

            if let Some(&tidx) = target_lookup.get(&(li, "o_proj")) {
                let gt = &gpu_targets[tidx];
                qlora_ext.launch_lora_bwd_batched_base(
                    sess,
                    lc.d_attn_ctx,
                    lw.d_wo,
                    gt.d_a,
                    gt.d_b,
                    d_dx_mid,
                    d_lora_mid,
                    gt.d_ga,
                    gt.d_gb,
                    if need_qkv_here { d_dattn_ctx } else { 0 },
                    seq_len as u32,
                    q_dim as u32,
                    h_dim as u32,
                    rank as u32,
                    scaling,
                )?;
            } else if need_qkv_here {
                qlora_ext.launch_base_matmul_nt(
                    sess,
                    d_dx_mid,
                    lw.d_wo,
                    d_dattn_ctx,
                    seq_len as u32,
                    q_dim as u32,
                    h_dim as u32,
                    false,
                )?;
            }
            if !need_qkv_here {
                break;
            }

            sess.launch_gqa_flash_bwd(
                lc.d_q,
                lc.d_k,
                lc.d_v,
                lc.d_attn_ctx,
                lc.d_lse,
                d_delta,
                d_dattn_ctx,
                d_dq,
                d_dk,
                d_dv,
                seq_len as u32,
                num_q as u32,
                num_kv as u32,
                head_dim as u32,
                attn_scale,
            )?;
            sess.launch_rope_f32(
                d_dq,
                d_dq,
                seq_len as u32,
                num_q as u32,
                head_dim as u32,
                lw.rope_theta,
                true,
            )?;
            sess.launch_rope_f32(
                d_dk,
                d_dk,
                seq_len as u32,
                num_kv as u32,
                head_dim as u32,
                lw.rope_theta,
                true,
            )?;

            // Q/K/V backward (+ optional LoRA dA, dB, dX) -> d_dn1
            sess.zero_device_f32(d_dn1, seq_len * h_dim)?;
            for (proj, d_w, d_g, out_d) in [
                ("q_proj", lw.d_wq, d_dq, q_dim),
                ("k_proj", lw.d_wk, d_dk, kv_dim),
                ("v_proj", lw.d_wv, d_dv, kv_dim),
            ] {
                if let Some(&tidx) = target_lookup.get(&(li, proj)) {
                    let gt = &gpu_targets[tidx];
                    qlora_ext.launch_lora_bwd_batched_base(
                        sess,
                        lc.d_n1,
                        d_w,
                        gt.d_a,
                        gt.d_b,
                        d_g,
                        d_lora_mid,
                        gt.d_ga,
                        gt.d_gb,
                        if li > 0 { d_tmp_h } else { 0 },
                        seq_len as u32,
                        h_dim as u32,
                        out_d as u32,
                        rank as u32,
                        scaling,
                    )?;
                    if li > 0 {
                        sess.launch_vec_add_f32(d_dn1, d_tmp_h, d_dn1, (seq_len * h_dim) as u32)?;
                    }
                } else if li > 0 {
                    qlora_ext.launch_base_matmul_nt(
                        sess,
                        d_g,
                        d_w,
                        d_dn1,
                        seq_len as u32,
                        h_dim as u32,
                        out_d as u32,
                        true,
                    )?;
                }
            }

            if li > 0 {
                sess.launch_rmsnorm_bwd(
                    d_boundaries[li],
                    lw.d_anorm,
                    lc.d_r1,
                    d_dn1,
                    d_dx_prev,
                    seq_len as u32,
                    h_dim as u32,
                )?;
                sess.launch_vec_add_f32(d_dx_prev, d_dx_mid, d_dx, (seq_len * h_dim) as u32)?;
            }
        }

        Ok(loss)
    };

    // Fixed diagnostic batch pre-update loss on GPU (R15).
    let mut diag_before_sum = 0.0_f64;
    for (x0, tgts_i32, sup_cnt) in &prefix_hiddens {
        diag_before_sum += run_sample_gpu(&sess, x0, tgts_i32, *sup_cnt, false, &mut host_losses)?;
    }
    let diag_loss_before = diag_before_sum / (prefix_hiddens.len().max(1) as f64);

    let mut host_grad_bufs: Vec<(Vec<f32>, Vec<f32>)> = targets
        .iter()
        .map(|t| (vec![0.0_f32; t.lora_a.len()], vec![0.0_f32; t.lora_b.len()]))
        .collect();
    let beta1 = 0.9_f32;
    let beta2 = 0.999_f32;
    let eps = 1e-8_f32;
    let mut steps_executed = 0_usize;
    let mut tokens_processed = 0_usize;
    let train_t0 = std::time::Instant::now();

    while (global_step as usize) < cfg.steps {
        let (x0, tgts_i32, sup_cnt) = &prefix_hiddens[sampler_cursor % prefix_hiddens.len()];
        sampler_cursor += 1;
        tokens_processed += tgts_i32.len();
        let _ = run_sample_gpu(&sess, x0, tgts_i32, *sup_cnt, true, &mut host_losses)?;

        let mut g_sq = 0.0_f64;
        for (idx, gt) in gpu_targets.iter().enumerate() {
            sess.download_f32(gt.d_ga, &mut host_grad_bufs[idx].0)?;
            sess.download_f32(gt.d_gb, &mut host_grad_bufs[idx].1)?;
            if host_grad_bufs[idx].0.iter().any(|g| !g.is_finite())
                || host_grad_bufs[idx].1.iter().any(|g| !g.is_finite())
            {
                return Err(CoreError::NumericalFault(
                    "non-finite CUDA multi-layer LoRA gradient (N09 aborted)",
                ));
            }
            for &g in host_grad_bufs[idx]
                .0
                .iter()
                .chain(host_grad_bufs[idx].1.iter())
            {
                g_sq += f64::from(g) * f64::from(g);
            }
        }
        let g_norm = g_sq.sqrt();
        let clip_scale = if g_norm > 1.0 {
            (1.0 / g_norm) as f32
        } else {
            1.0_f32
        };

        let t = (global_step + 1) as i32;
        let inv_bc1 = 1.0_f32 / (1.0_f32 - beta1.powi(t));
        let inv_bc2 = 1.0_f32 / (1.0_f32 - beta2.powi(t));
        for gt in &gpu_targets {
            sess.launch_adamw_step_f32(
                gt.d_a,
                gt.d_ga,
                gt.d_ma,
                gt.d_va,
                (gt.in_features * rank) as u32,
                cfg.lr as f32,
                beta1,
                beta2,
                eps,
                0.0,
                inv_bc1,
                inv_bc2,
                clip_scale,
            )?;
            sess.launch_adamw_step_f32(
                gt.d_b,
                gt.d_gb,
                gt.d_mb,
                gt.d_vb,
                (rank * gt.out_features) as u32,
                cfg.lr as f32,
                beta1,
                beta2,
                eps,
                0.0,
                inv_bc1,
                inv_bc2,
                clip_scale,
            )?;
        }
        sess.sync_stream()?;
        global_step += 1;
        steps_executed += 1;
    }
    let train_secs = train_t0.elapsed().as_secs_f64();
    let step_ms = if steps_executed > 0 {
        (train_secs * 1_000.0) / (steps_executed as f64)
    } else {
        0.0
    };
    let tok_per_s = if train_secs > 0.0 {
        (tokens_processed as f64) / train_secs
    } else {
        0.0
    };

    let mut diag_after_sum = 0.0_f64;
    for (x0, tgts_i32, sup_cnt) in &prefix_hiddens {
        diag_after_sum += run_sample_gpu(&sess, x0, tgts_i32, *sup_cnt, false, &mut host_losses)?;
    }
    let diag_loss_after = diag_after_sum / (prefix_hiddens.len().max(1) as f64);

    for (idx, (t, gt)) in targets.iter_mut().zip(gpu_targets.iter()).enumerate() {
        sess.download_f32(gt.d_a, &mut t.lora_a)?;
        sess.download_f32(gt.d_b, &mut t.lora_b)?;
        if save_ckpt.is_some() {
            sess.download_f32(gt.d_ma, &mut init_moments[idx].ma)?;
            sess.download_f32(gt.d_va, &mut init_moments[idx].va)?;
            sess.download_f32(gt.d_mb, &mut init_moments[idx].mb)?;
            sess.download_f32(gt.d_vb, &mut init_moments[idx].vb)?;
        }
    }
    let cuda_sync_count = sess.sync_count();
    drop(sess);

    if let Some(sp) = save_ckpt {
        let mut tensors = Vec::with_capacity(targets.len() * 2);
        let mut moments = BTreeMap::new();
        for (idx, t) in targets.iter().enumerate() {
            let pid_a = registry.key_to_id[&format!("{}.lora_a", t.canonical_key)];
            let pid_b = registry.key_to_id[&format!("{}.lora_b", t.canonical_key)];
            tensors.push((pid_a.0, t.lora_a.clone()));
            tensors.push((pid_b.0, t.lora_b.clone()));
            moments.insert(
                pid_a,
                ParamMomentState {
                    exp_avg: std::mem::take(&mut init_moments[idx].ma),
                    exp_avg_sq: std::mem::take(&mut init_moments[idx].va),
                },
            );
            moments.insert(
                pid_b,
                ParamMomentState {
                    exp_avg: std::mem::take(&mut init_moments[idx].mb),
                    exp_avg_sq: std::mem::take(&mut init_moments[idx].vb),
                },
            );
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
            global_step,
            &ckpt_binding,
        )?;
    }

    let receipt_after = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-cuda-lora-multi-train",
        None,
        Some(&cfg.run_id),
    )?;
    if receipt_before.base_sha256 != receipt_after.base_sha256 {
        return Err(CoreError::ArtifactVerify(
            "frozen base model SHA-256 mutated during CUDA multi-layer LoRA training",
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
        magnitude_mode: if precision == CudaTrainPrecision::Nf4 {
            "qlora_nf4_b32".to_string()
        } else {
            "plain_lora".to_string()
        },
        base_model_id: model_id.clone(),
        base_sha256: receipt_after.base_sha256.clone(),
        tokenizer_sha256: receipt_after.tokenizer_sha256.clone(),
        registry_sha256: registry.registry_sha256.clone(),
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
    let bundle_sha256 = bundle.bundle_sha256;

    Ok(MultiLayerLoraReport {
        artifact_id: cfg.artifact_id.clone(),
        schema_version: TV_LORA_V2_SCHEMA.to_string(),
        base_model_id: model_id,
        base_sha256_before: receipt_before.base_sha256,
        base_sha256_after: receipt_after.base_sha256,
        bundle_sha256,
        registry_sha256: registry.registry_sha256,
        target_stats,
        start_step,
        steps_executed,
        end_step: global_step,
        supervised_tokens,
        diag_loss_before,
        diag_loss_after,
        attn_workspace_bytes,
        ce_chunk_tokens,
        peak_vram_alloc_bytes,
        requested_grad_ckpt: scope.grad_checkpoint,
        effective_grad_ckpt: use_grad_ckpt,
        cuda_sync_count,
        host_rss_bytes: crate::rsi_lora_multi::read_current_host_rss_bytes(),
        step_ms,
        tok_per_s,
        precision: precision.as_str().to_string(),
        base_weight_bytes,
        fp32_equiv_base_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
#[cfg(not(feature = "cuda"))]
pub fn run_cuda_multilayer_lora_training_with_scope(
    _model_dir: &Path,
    _dataset_path: &Path,
    _manifest_path: Option<&Path>,
    _out_dir: &Path,
    _cfg: &MultiLayerLoraConfig,
    _scope: &MultiLayerLoraScope,
    _resume_ckpt: Option<&Path>,
    _save_ckpt: Option<&Path>,
) -> CoreResult<MultiLayerLoraReport> {
    Err(CoreError::Unsupported(
        "requested backend `cuda` unavailable: binary compiled without `--features cuda` (no silent CPU fallback)",
    ))
}
