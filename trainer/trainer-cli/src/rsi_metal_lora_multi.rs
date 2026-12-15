//! TV-18: Native Apple Silicon Metal Multi-Layer & All-Projection LoRA Trainer (`tv-lora-v2`).
//!
//! Runs forward, causal streaming Flash GQA, exact reverse-mode backward through all 7 GQA/FFN
//! projections (`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`), optional layer
//! activation checkpointing (`--grad-checkpoint`), chunked vocabulary CE, and on-GPU FP32 AdamW
//! directly on the Apple Silicon GPU via `tensvode_metal_core::MetalTrainBackwardSession`.
//! Zero silent CPU fallback: on non-Apple targets or without `--features metal`, returns
//! `Err(CoreError::Unsupported(...))`.

use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};

use crate::rsi_lora_multi::{MultiLayerLoraConfig, MultiLayerLoraReport, MultiLayerLoraScope};

/// Probes whether native Apple Silicon Metal GPU training is live on this host.
pub fn ensure_live_metal_training_available() -> CoreResult<()> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        tensvode_metal_core::ensure_live_metal_training_session()
    }
    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    {
        Err(CoreError::Unsupported(
            "requested backend `metal` requires macOS/iOS built with --features metal (no silent CPU fallback)",
        ))
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub fn run_metal_multilayer_lora_training_with_scope(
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

    use tensvode_core_traits::Tokenizer;
    use tensvode_engine_sdk::{
        MultiLoraAdapterBundle, MultiLoraTargetEntry, compute_model_identity_receipt,
        load_local_model_engine,
    };
    use tensvode_finetune_qlora::FrozenNf4BaseMatrix;
    use tensvode_loader_tokenizer::HfJsonTokenizer;
    use tensvode_metal_core::{
        MetalBackendHandle, MetalBaseMatrix, MetalTrainBackwardSession, MetalTrainBuffer,
        MetalTrainPrecision, MetalTrainQloraExt,
    };
    use tensvode_optimizer_state::ParamMomentState;

    use crate::rsi_cuda_lora::{
        load_lora_resume_checkpoint_bound, save_lora_resume_checkpoint_bound,
    };
    use crate::rsi_cuda_train::plan_vocab_chunk_rows;
    use crate::rsi_data::ingest_prx_trajectory_jsonl;
    use crate::rsi_lora_multi::{
        MultiLayerLoraTarget, TV_LORA_V2_SCHEMA, TargetUpdateStat, build_multilayer_lora_binding,
        read_current_host_rss_bytes,
    };
    use crate::rsi_post_train::DeterministicParamRegistry;
    use crate::rsi_sft::{MaskedSftSample, build_prx_assistant_sft_mask, l2_diff};

    if cfg.rank == 0 || cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err(CoreError::Config(
            "Metal multi-layer LoRA requires rank >= 1, steps >= 1, finite lr > 0",
        ));
    }

    let handle = MetalBackendHandle::new();
    let mut sess = handle.create_train_backward_session()?;
    let precision = MetalTrainPrecision::parse_str(if cfg.precision.is_empty() {
        "fp32"
    } else {
        &cfg.precision
    })?;
    let qlora_ext = MetalTrainQloraExt::new(&sess)?;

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
        "hf-metal-lora-multi-train",
        None,
        Some(&cfg.run_id),
    )?;
    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    if model.gqa_blocks.is_empty() {
        return Err(CoreError::Config(
            "Metal multi-layer LoRA requires >= 1 physical GQA layer",
        ));
    }

    let tok_bytes = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;
    let encode_fn = |text: &str| -> CoreResult<Vec<u32>> {
        let enc = tokenizer.encode_bytes(text.as_bytes(), None)?;
        Ok(enc.tokens.into_iter().map(|t| t.0).collect())
    };

    let mut masked: Vec<MaskedSftSample> = Vec::new();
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
            "dataset produced zero supervised assistant tokens for Metal multi-layer LoRA",
        ));
    }

    let num_layers = model.gqa_blocks.len();
    let start_layer = scope.resolve_start_layer(num_layers);
    let h_dim = model.config.hidden_dim;
    let v_dim = model.config.vocab_size;
    let num_q = model.config.num_q_heads;
    let num_kv = model.config.num_kv_heads;
    let head_dim = model.config.head_dim;
    let q_dim = num_q * head_dim;
    let kv_dim = num_kv * head_dim;
    let f_dim = model.gqa_blocks[0].3.gate_proj.out_features;
    let max_seq = masked.iter().map(|m| m.input_ids.len()).max().unwrap_or(1);

    // Initialize deterministic multi-layer LoRA targets (identical SplitMix64 + scale to CPU/CUDA!).
    let scaling = cfg.alpha / (cfg.rank as f32);
    let mut rng_state = cfg.seed ^ 0x5456_4D4C_4F52_4132_u64;
    let mut next_a = |in_f: usize, r: usize| -> Vec<f32> {
        let bound = 1.0_f32 / (in_f.max(1) as f32).sqrt();
        let mut out = vec![0.0_f32; in_f * r];
        for slot in &mut out {
            rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = (((z ^ (z >> 31)) >> 40) as f32) / ((1_u32 << 24) as f32);
            *slot = (u * 2.0 - 1.0) * bound;
        }
        out
    };

    let mut targets: Vec<MultiLayerLoraTarget> = Vec::new();
    let mut reg_keys: Vec<String> = Vec::new();
    for (l, (_, gqa, _, ffn)) in model
        .gqa_blocks
        .iter()
        .enumerate()
        .take(num_layers)
        .skip(start_layer)
    {
        for proj_name in &scope.target_projs {
            let (in_f, out_f) = match proj_name.as_str() {
                "q_proj" => (gqa.q_proj.in_features, gqa.q_proj.out_features),
                "k_proj" => (gqa.k_proj.in_features, gqa.k_proj.out_features),
                "v_proj" => (gqa.v_proj.in_features, gqa.v_proj.out_features),
                "o_proj" => (gqa.o_proj.in_features, gqa.o_proj.out_features),
                "gate_proj" => (ffn.gate_proj.in_features, ffn.gate_proj.out_features),
                "up_proj" => (ffn.up_proj.in_features, ffn.up_proj.out_features),
                "down_proj" => (ffn.down_proj.in_features, ffn.down_proj.out_features),
                _ => {
                    return Err(CoreError::Config(
                        "unsupported projection for Metal multi-layer LoRA",
                    ));
                }
            };
            let canonical_key = format!("gqa_blocks.{l}.{proj_name}");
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
    let ckpt_binding = build_multilayer_lora_binding(cfg, &registry, &targets);
    let init_weights: Vec<(Vec<f32>, Vec<f32>)> = targets
        .iter()
        .map(|t| (t.lora_a.clone(), t.lora_b.clone()))
        .collect();

    let mut global_step = 0_u64;
    let mut sampler_cursor = 0_usize;
    let mut opt_step_t = 0_u64;
    let mut init_moments: BTreeMap<tensvode_core_types::ParamId, ParamMomentState> =
        BTreeMap::new();

    if let Some(rp) = resume_ckpt {
        let loaded = load_lora_resume_checkpoint_bound(
            rp,
            &receipt_before.base_sha256,
            &ingest.dataset_sha256,
            &ckpt_binding,
        )?;
        global_step = loaded.inner.global_step;
        sampler_cursor = loaded.inner.sampler_cursor;
        opt_step_t = loaded.inner.optimizer.step_count;
        for t in &mut targets {
            let pid_a = registry.key_to_id[&format!("{}.lora_a", t.canonical_key)];
            let pid_b = registry.key_to_id[&format!("{}.lora_b", t.canonical_key)];
            let aw = loaded
                .inner
                .master_weights
                .get(&pid_a)
                .ok_or(CoreError::ArtifactCorrupted("missing Metal LoRA A in ckpt"))?;
            let bw = loaded
                .inner
                .master_weights
                .get(&pid_b)
                .ok_or(CoreError::ArtifactCorrupted("missing Metal LoRA B in ckpt"))?;
            t.lora_a.clone_from(aw);
            t.lora_b.clone_from(bw);
            for pid in [pid_a, pid_b] {
                if let Some(m) = loaded.inner.optimizer.moments.get(&pid) {
                    init_moments.insert(pid, m.clone());
                }
            }
        }
    }
    let start_step = global_step;

    // Upload frozen transformer layer weights (all layers 0..num_layers) onto Apple GPU
    // in requested storage precision (`fp32` | `fp16` | `bf16` | 4-bit double-quant `nf4`).
    struct GpuLayerWeights {
        anorm_w: MetalTrainBuffer,
        anorm_eps: f32,
        wq: MetalBaseMatrix,
        wk: MetalBaseMatrix,
        wv: MetalBaseMatrix,
        wo: MetalBaseMatrix,
        bq: Option<MetalTrainBuffer>,
        bk: Option<MetalTrainBuffer>,
        bv: Option<MetalTrainBuffer>,
        rope_theta: f32,
        fnorm_w: MetalTrainBuffer,
        fnorm_eps: f32,
        wgate: MetalBaseMatrix,
        wup: MetalBaseMatrix,
        wdown: MetalBaseMatrix,
    }
    let mut base_weight_bytes = 0_usize;
    let mut fp32_equiv_base_bytes = 0_usize;
    let upload_base = |sess: &mut MetalTrainBackwardSession,
                       w: &[f32],
                       in_f: usize,
                       out_f: usize,
                       bw_bytes: &mut usize,
                       fp32_bytes: &mut usize|
     -> CoreResult<MetalBaseMatrix> {
        *fp32_bytes += w.len() * 4;
        let m = if precision == MetalTrainPrecision::Nf4 {
            let q = FrozenNf4BaseMatrix::quantize_from_f32(w, in_f, out_f, 32)?;
            MetalTrainQloraExt::upload_nf4_base_matrix(
                sess,
                &q.packed_nibbles,
                &q.quant_block_scales,
                q.super_scale,
                q.block_size,
            )?
        } else {
            MetalTrainQloraExt::upload_dense_base_matrix(sess, w, precision)?
        };
        *bw_bytes += m.byte_len();
        Ok(m)
    };
    let mut gpu_layers = Vec::with_capacity(num_layers);
    for (anorm, gqa, fnorm, ffn) in &model.gqa_blocks {
        let bq = match gqa.q_bias {
            Some(ref b) => Some(sess.upload_f32(b)?),
            None => None,
        };
        let bk = match gqa.k_bias {
            Some(ref b) => Some(sess.upload_f32(b)?),
            None => None,
        };
        let bv = match gqa.v_bias {
            Some(ref b) => Some(sess.upload_f32(b)?),
            None => None,
        };
        gpu_layers.push(GpuLayerWeights {
            anorm_w: sess.upload_f32(&anorm.weight)?,
            anorm_eps: anorm.eps,
            wq: upload_base(
                &mut sess,
                &gqa.q_proj.weight,
                gqa.q_proj.in_features,
                gqa.q_proj.out_features,
                &mut base_weight_bytes,
                &mut fp32_equiv_base_bytes,
            )?,
            wk: upload_base(
                &mut sess,
                &gqa.k_proj.weight,
                gqa.k_proj.in_features,
                gqa.k_proj.out_features,
                &mut base_weight_bytes,
                &mut fp32_equiv_base_bytes,
            )?,
            wv: upload_base(
                &mut sess,
                &gqa.v_proj.weight,
                gqa.v_proj.in_features,
                gqa.v_proj.out_features,
                &mut base_weight_bytes,
                &mut fp32_equiv_base_bytes,
            )?,
            wo: upload_base(
                &mut sess,
                &gqa.o_proj.weight,
                gqa.o_proj.in_features,
                gqa.o_proj.out_features,
                &mut base_weight_bytes,
                &mut fp32_equiv_base_bytes,
            )?,
            bq,
            bk,
            bv,
            rope_theta: gqa.rope_theta,
            fnorm_w: sess.upload_f32(&fnorm.weight)?,
            fnorm_eps: fnorm.eps,
            wgate: upload_base(
                &mut sess,
                &ffn.gate_proj.weight,
                ffn.gate_proj.in_features,
                ffn.gate_proj.out_features,
                &mut base_weight_bytes,
                &mut fp32_equiv_base_bytes,
            )?,
            wup: upload_base(
                &mut sess,
                &ffn.up_proj.weight,
                ffn.up_proj.in_features,
                ffn.up_proj.out_features,
                &mut base_weight_bytes,
                &mut fp32_equiv_base_bytes,
            )?,
            wdown: upload_base(
                &mut sess,
                &ffn.down_proj.weight,
                ffn.down_proj.in_features,
                ffn.down_proj.out_features,
                &mut base_weight_bytes,
                &mut fp32_equiv_base_bytes,
            )?,
        });
    }
    let d_final_norm = sess.upload_f32(&model.final_norm.weight)?;
    let d_lm_head = sess.upload_f32(&model.heads.lm_head.weight)?;

    // Upload LoRA A/B weights, gradients, and AdamW moments onto Apple GPU.
    struct GpuLoraTarget {
        in_features: usize,
        out_features: usize,
        rank: usize,
        scaling: f32,
        a: MetalTrainBuffer,
        b: MetalTrainBuffer,
        ga: MetalTrainBuffer,
        gb: MetalTrainBuffer,
        ma: MetalTrainBuffer,
        va: MetalTrainBuffer,
        mb: MetalTrainBuffer,
        vb: MetalTrainBuffer,
    }
    let mut target_map: BTreeMap<(usize, String), usize> = BTreeMap::new();
    let mut gpu_targets = Vec::with_capacity(targets.len());
    for (idx, t) in targets.iter().enumerate() {
        target_map.insert((t.layer_idx, t.proj_name.clone()), idx);
        let pid_a = registry.key_to_id[&format!("{}.lora_a", t.canonical_key)];
        let pid_b = registry.key_to_id[&format!("{}.lora_b", t.canonical_key)];
        let (ma_v, va_v) = init_moments.get(&pid_a).map_or_else(
            || (vec![0.0_f32; t.lora_a.len()], vec![0.0_f32; t.lora_a.len()]),
            |m| (m.exp_avg.clone(), m.exp_avg_sq.clone()),
        );
        let (mb_v, vb_v) = init_moments.get(&pid_b).map_or_else(
            || (vec![0.0_f32; t.lora_b.len()], vec![0.0_f32; t.lora_b.len()]),
            |m| (m.exp_avg.clone(), m.exp_avg_sq.clone()),
        );
        gpu_targets.push(GpuLoraTarget {
            in_features: t.in_features,
            out_features: t.out_features,
            rank: t.rank,
            scaling: t.scaling,
            a: sess.upload_f32(&t.lora_a)?,
            b: sess.upload_f32(&t.lora_b)?,
            ga: sess.alloc_f32(t.lora_a.len())?,
            gb: sess.alloc_f32(t.lora_b.len())?,
            ma: sess.upload_f32(&ma_v)?,
            va: sess.upload_f32(&va_v)?,
            mb: sess.upload_f32(&mb_v)?,
            vb: sess.upload_f32(&vb_v)?,
        });
    }

    // Allocate shared activation & backward workspaces.
    struct LayerActCache {
        x_in: MetalTrainBuffer,
        n1: MetalTrainBuffer,
        r1: MetalTrainBuffer,
        q: MetalTrainBuffer,
        k: MetalTrainBuffer,
        v: MetalTrainBuffer,
        lse: MetalTrainBuffer,
        attn_ctx: MetalTrainBuffer,
        x_mid: MetalTrainBuffer,
        n2: MetalTrainBuffer,
        r2: MetalTrainBuffer,
        gate: MetalTrainBuffer,
        up: MetalTrainBuffer,
        act: MetalTrainBuffer,
    }
    let alloc_layer_cache = |sess: &MetalTrainBackwardSession| -> CoreResult<LayerActCache> {
        Ok(LayerActCache {
            x_in: sess.alloc_f32(max_seq * h_dim)?,
            n1: sess.alloc_f32(max_seq * h_dim)?,
            r1: sess.alloc_f32(max_seq)?,
            q: sess.alloc_f32(max_seq * q_dim)?,
            k: sess.alloc_f32(max_seq * kv_dim)?,
            v: sess.alloc_f32(max_seq * kv_dim)?,
            lse: sess.alloc_f32(num_q * max_seq)?,
            attn_ctx: sess.alloc_f32(max_seq * q_dim)?,
            x_mid: sess.alloc_f32(max_seq * h_dim)?,
            n2: sess.alloc_f32(max_seq * h_dim)?,
            r2: sess.alloc_f32(max_seq)?,
            gate: sess.alloc_f32(max_seq * f_dim)?,
            up: sess.alloc_f32(max_seq * f_dim)?,
            act: sess.alloc_f32(max_seq * f_dim)?,
        })
    };

    let active_layers = num_layers - start_layer;
    let use_ckpt = scope.grad_checkpoint;
    let mut full_caches: Vec<LayerActCache> = Vec::new();
    let mut ckpt_bounds: Vec<MetalTrainBuffer> = Vec::new();
    let mut scratch_cache: Option<LayerActCache> = None;
    if use_ckpt {
        for _ in 0..active_layers {
            ckpt_bounds.push(sess.alloc_f32(max_seq * h_dim)?);
        }
        scratch_cache = Some(alloc_layer_cache(&sess)?);
    } else {
        for _ in 0..active_layers {
            full_caches.push(alloc_layer_cache(&sess)?);
        }
        if start_layer > 0 {
            scratch_cache = Some(alloc_layer_cache(&sess)?);
        }
    }

    let d_x_cur = sess.alloc_f32(max_seq * h_dim)?;
    let d_x_next = sess.alloc_f32(max_seq * h_dim)?;
    let d_fh = sess.alloc_f32(max_seq * h_dim)?;
    let d_rf = sess.alloc_f32(max_seq)?;
    let d_dx = sess.alloc_f32(max_seq * h_dim)?;
    let d_dx_prev = sess.alloc_f32(max_seq * h_dim)?;
    let d_dx_mid = sess.alloc_f32(max_seq * h_dim)?;
    let d_dfh = sess.alloc_f32(max_seq * h_dim)?;
    let d_dact = sess.alloc_f32(max_seq * f_dim)?;
    let d_dgate = sess.alloc_f32(max_seq * f_dim)?;
    let d_dup = sess.alloc_f32(max_seq * f_dim)?;
    let d_dn2 = sess.alloc_f32(max_seq * h_dim)?;
    let d_dattn = sess.alloc_f32(max_seq * q_dim)?;
    let d_dq = sess.alloc_f32(max_seq * q_dim)?;
    let d_dk = sess.alloc_f32(max_seq * kv_dim)?;
    let d_dv = sess.alloc_f32(max_seq * kv_dim)?;
    let d_dn1 = sess.alloc_f32(max_seq * h_dim)?;
    let d_lora_mid = sess.alloc_f32(max_seq * cfg.rank)?;

    let ce_chunk_rows = plan_vocab_chunk_rows(max_seq, v_dim, 2, None)?;
    let d_logits = sess.alloc_f32(ce_chunk_rows * v_dim)?;
    let d_grad_logits = sess.alloc_f32(ce_chunk_rows * v_dim)?;
    let d_targets_i32 = sess.alloc_i32(ce_chunk_rows)?;
    let d_row_losses = sess.alloc_f32(ce_chunk_rows)?;
    let d_chunk_fh = sess.alloc_f32(ce_chunk_rows * h_dim)?;
    let d_chunk_dfh = sess.alloc_f32(ce_chunk_rows * h_dim)?;

    let attn_workspace_bytes = num_q * max_seq * 4;

    let forward_one_layer_gpu = |sess: &mut MetalTrainBackwardSession,
                                 l: usize,
                                 seq_len: usize,
                                 x_in_buf: &MetalTrainBuffer,
                                 x_out_buf: &MetalTrainBuffer,
                                 c: &LayerActCache,
                                 gpu_targets: &[GpuLoraTarget]|
     -> CoreResult<()> {
        let lw = &gpu_layers[l];
        sess.copy_f32(&c.x_in, x_in_buf, seq_len * h_dim)?;
        sess.launch_rmsnorm_fwd(
            &c.x_in,
            &lw.anorm_w,
            &c.n1,
            &c.r1,
            seq_len,
            h_dim,
            lw.anorm_eps,
        )?;

        qlora_ext.launch_base_matmul_nn(sess, &c.n1, &lw.wq, &c.q, seq_len, h_dim, q_dim, false)?;
        if let Some(&idx) = target_map.get(&(l, "q_proj".to_string())) {
            let gt = &gpu_targets[idx];
            sess.launch_lora_fwd_batched(
                &c.n1,
                &gt.a,
                &gt.b,
                &c.q,
                &d_lora_mid,
                seq_len,
                gt.in_features,
                gt.rank,
                gt.out_features,
                gt.scaling,
            )?;
        }
        if let Some(ref b) = lw.bq {
            sess.launch_bias_add_rows(&c.q, b, seq_len, q_dim)?;
        }

        qlora_ext
            .launch_base_matmul_nn(sess, &c.n1, &lw.wk, &c.k, seq_len, h_dim, kv_dim, false)?;
        if let Some(&idx) = target_map.get(&(l, "k_proj".to_string())) {
            let gt = &gpu_targets[idx];
            sess.launch_lora_fwd_batched(
                &c.n1,
                &gt.a,
                &gt.b,
                &c.k,
                &d_lora_mid,
                seq_len,
                gt.in_features,
                gt.rank,
                gt.out_features,
                gt.scaling,
            )?;
        }
        if let Some(ref b) = lw.bk {
            sess.launch_bias_add_rows(&c.k, b, seq_len, kv_dim)?;
        }

        qlora_ext
            .launch_base_matmul_nn(sess, &c.n1, &lw.wv, &c.v, seq_len, h_dim, kv_dim, false)?;
        if let Some(&idx) = target_map.get(&(l, "v_proj".to_string())) {
            let gt = &gpu_targets[idx];
            sess.launch_lora_fwd_batched(
                &c.n1,
                &gt.a,
                &gt.b,
                &c.v,
                &d_lora_mid,
                seq_len,
                gt.in_features,
                gt.rank,
                gt.out_features,
                gt.scaling,
            )?;
        }
        if let Some(ref b) = lw.bv {
            sess.launch_bias_add_rows(&c.v, b, seq_len, kv_dim)?;
        }

        if head_dim >= 2 && head_dim % 2 == 0 {
            sess.launch_rope(&c.q, seq_len, num_q, head_dim, lw.rope_theta, false)?;
            sess.launch_rope(&c.k, seq_len, num_kv, head_dim, lw.rope_theta, false)?;
        }

        sess.launch_gqa_flash_fwd(
            &c.q,
            &c.k,
            &c.v,
            &c.attn_ctx,
            &c.lse,
            seq_len,
            num_q,
            num_kv,
            head_dim,
        )?;
        qlora_ext.launch_base_matmul_nn(
            sess,
            &c.attn_ctx,
            &lw.wo,
            &c.x_mid,
            seq_len,
            q_dim,
            h_dim,
            false,
        )?;
        if let Some(&idx) = target_map.get(&(l, "o_proj".to_string())) {
            let gt = &gpu_targets[idx];
            sess.launch_lora_fwd_batched(
                &c.attn_ctx,
                &gt.a,
                &gt.b,
                &c.x_mid,
                &d_lora_mid,
                seq_len,
                gt.in_features,
                gt.rank,
                gt.out_features,
                gt.scaling,
            )?;
        }
        sess.launch_vec_add_inplace(&c.x_in, &c.x_mid, seq_len * h_dim)?;

        sess.launch_rmsnorm_fwd(
            &c.x_mid,
            &lw.fnorm_w,
            &c.n2,
            &c.r2,
            seq_len,
            h_dim,
            lw.fnorm_eps,
        )?;
        qlora_ext.launch_base_matmul_nn(
            sess, &c.n2, &lw.wgate, &c.gate, seq_len, h_dim, f_dim, false,
        )?;
        if let Some(&idx) = target_map.get(&(l, "gate_proj".to_string())) {
            let gt = &gpu_targets[idx];
            sess.launch_lora_fwd_batched(
                &c.n2,
                &gt.a,
                &gt.b,
                &c.gate,
                &d_lora_mid,
                seq_len,
                gt.in_features,
                gt.rank,
                gt.out_features,
                gt.scaling,
            )?;
        }
        qlora_ext
            .launch_base_matmul_nn(sess, &c.n2, &lw.wup, &c.up, seq_len, h_dim, f_dim, false)?;
        if let Some(&idx) = target_map.get(&(l, "up_proj".to_string())) {
            let gt = &gpu_targets[idx];
            sess.launch_lora_fwd_batched(
                &c.n2,
                &gt.a,
                &gt.b,
                &c.up,
                &d_lora_mid,
                seq_len,
                gt.in_features,
                gt.rank,
                gt.out_features,
                gt.scaling,
            )?;
        }
        sess.launch_swiglu_fwd(&c.gate, &c.up, &c.act, seq_len * f_dim)?;
        qlora_ext.launch_base_matmul_nn(
            sess, &c.act, &lw.wdown, x_out_buf, seq_len, f_dim, h_dim, false,
        )?;
        if let Some(&idx) = target_map.get(&(l, "down_proj".to_string())) {
            let gt = &gpu_targets[idx];
            sess.launch_lora_fwd_batched(
                &c.act,
                &gt.a,
                &gt.b,
                x_out_buf,
                &d_lora_mid,
                seq_len,
                gt.in_features,
                gt.rank,
                gt.out_features,
                gt.scaling,
            )?;
        }
        sess.launch_vec_add_inplace(&c.x_mid, x_out_buf, seq_len * h_dim)?;
        Ok(())
    };

    let run_sample_fwd_bwd = |sess: &mut MetalTrainBackwardSession,
                              sample: &MaskedSftSample,
                              gpu_targets: &[GpuLoraTarget],
                              do_backward: bool|
     -> CoreResult<f64> {
        let seq_len = sample.input_ids.len();
        let sup_count = sample.target_ids.iter().filter(|t| t.is_some()).count();
        let inv_sup = 1.0_f32 / (sup_count.max(1) as f32);

        // Embedding lookup on host -> upload once to Apple unified memory.
        let mut x_host = Vec::with_capacity(seq_len * h_dim);
        for &tok in &sample.input_ids {
            let tid = (tok as usize).min(v_dim - 1);
            x_host.extend_from_slice(&model.embedding.table[tid * h_dim..(tid + 1) * h_dim]);
        }
        sess.upload_f32_into(&d_x_cur, &x_host)?;

        if do_backward {
            for gt in gpu_targets {
                sess.zero_f32(&gt.ga, gt.in_features * gt.rank)?;
                sess.zero_f32(&gt.gb, gt.rank * gt.out_features)?;
            }
        }

        for l in 0..num_layers {
            if l >= start_layer {
                let rel = l - start_layer;
                if use_ckpt {
                    sess.copy_f32(&ckpt_bounds[rel], &d_x_cur, seq_len * h_dim)?;
                    let sc = scratch_cache
                        .as_ref()
                        .ok_or(CoreError::InvalidLayout("missing Metal scratch cache"))?;
                    forward_one_layer_gpu(sess, l, seq_len, &d_x_cur, &d_x_next, sc, gpu_targets)?;
                } else {
                    forward_one_layer_gpu(
                        sess,
                        l,
                        seq_len,
                        &d_x_cur,
                        &d_x_next,
                        &full_caches[rel],
                        gpu_targets,
                    )?;
                }
            } else {
                let sc = scratch_cache
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("missing Metal scratch cache"))?;
                forward_one_layer_gpu(sess, l, seq_len, &d_x_cur, &d_x_next, sc, gpu_targets)?;
            }
            sess.copy_f32(&d_x_cur, &d_x_next, seq_len * h_dim)?;
        }

        // Final RMSNorm + chunked CE loss & d_fh.
        sess.launch_rmsnorm_fwd(
            &d_x_cur,
            &d_final_norm,
            &d_fh,
            &d_rf,
            seq_len,
            h_dim,
            model.final_norm.eps,
        )?;
        let fh_host = sess.download_f32(&d_fh, seq_len * h_dim)?;
        let mut dfh_host = vec![0.0_f32; seq_len * h_dim];
        let mut total_loss = 0.0_f64;

        let mut chunk_start = 0_usize;
        while chunk_start < seq_len {
            let chunk_len = (seq_len - chunk_start).min(ce_chunk_rows);
            let mut tgt_i32 = Vec::with_capacity(chunk_len);
            for tgt_opt in sample.target_ids.iter().skip(chunk_start).take(chunk_len) {
                tgt_i32.push(tgt_opt.map_or(-1_i32, |v| v as i32));
            }
            sess.upload_f32_into(
                &d_chunk_fh,
                &fh_host[chunk_start * h_dim..(chunk_start + chunk_len) * h_dim],
            )?;
            sess.upload_i32_into(&d_targets_i32, &tgt_i32)?;
            sess.launch_matmul(
                &d_chunk_fh,
                &d_lm_head,
                &d_logits,
                chunk_len,
                h_dim,
                v_dim,
                false,
            )?;
            sess.launch_chunked_ce_fwd_bwd(
                &d_logits,
                &d_targets_i32,
                &d_grad_logits,
                &d_row_losses,
                chunk_len,
                v_dim,
                inv_sup,
            )?;
            let losses = sess.download_f32(&d_row_losses, chunk_len)?;
            for &lv in &losses {
                total_loss += f64::from(lv);
            }
            if do_backward {
                sess.launch_matmul_nt(
                    &d_grad_logits,
                    &d_lm_head,
                    &d_chunk_dfh,
                    chunk_len,
                    v_dim,
                    h_dim,
                    false,
                )?;
                let chunk_dfh = sess.download_f32(&d_chunk_dfh, chunk_len * h_dim)?;
                dfh_host[chunk_start * h_dim..(chunk_start + chunk_len) * h_dim]
                    .copy_from_slice(&chunk_dfh);
            }
            chunk_start += chunk_len;
        }

        let mean_loss = total_loss / (sup_count.max(1) as f64);
        if !do_backward {
            return Ok(mean_loss);
        }

        sess.upload_f32_into(&d_dfh, &dfh_host)?;
        sess.launch_rmsnorm_bwd(
            &d_x_cur,
            &d_final_norm,
            &d_rf,
            &d_dfh,
            &d_dx,
            seq_len,
            h_dim,
        )?;

        // Reverse-mode backward from num_layers-1 down to start_layer on Apple GPU.
        for l in (start_layer..num_layers).rev() {
            let rel = l - start_layer;
            let lw = &gpu_layers[l];
            let c: &LayerActCache = if use_ckpt {
                let sc = scratch_cache
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("missing Metal scratch cache"))?;
                forward_one_layer_gpu(
                    sess,
                    l,
                    seq_len,
                    &ckpt_bounds[rel],
                    &d_x_next,
                    sc,
                    gpu_targets,
                )?;
                sc
            } else {
                &full_caches[rel]
            };

            // FFN backward: down_proj -> SwiGLU -> gate/up -> ffn_norm + residual.
            qlora_ext.launch_base_matmul_nt(
                sess, &d_dx, &lw.wdown, &d_dact, seq_len, h_dim, f_dim, false,
            )?;
            if let Some(&idx) = target_map.get(&(l, "down_proj".to_string())) {
                let gt = &gpu_targets[idx];
                sess.launch_lora_bwd_batched(
                    &c.act,
                    &d_dx,
                    &gt.a,
                    &gt.b,
                    &gt.ga,
                    &gt.gb,
                    &d_dact,
                    &d_lora_mid,
                    seq_len,
                    gt.in_features,
                    gt.rank,
                    gt.out_features,
                    gt.scaling,
                )?;
            }
            sess.launch_swiglu_bwd(&c.gate, &c.up, &d_dact, &d_dgate, &d_dup, seq_len * f_dim)?;
            qlora_ext.launch_base_matmul_nt(
                sess, &d_dgate, &lw.wgate, &d_dn2, seq_len, f_dim, h_dim, false,
            )?;
            if let Some(&idx) = target_map.get(&(l, "gate_proj".to_string())) {
                let gt = &gpu_targets[idx];
                sess.launch_lora_bwd_batched(
                    &c.n2,
                    &d_dgate,
                    &gt.a,
                    &gt.b,
                    &gt.ga,
                    &gt.gb,
                    &d_dn2,
                    &d_lora_mid,
                    seq_len,
                    gt.in_features,
                    gt.rank,
                    gt.out_features,
                    gt.scaling,
                )?;
            }
            qlora_ext.launch_base_matmul_nt(
                sess, &d_dup, &lw.wup, &d_dn2, seq_len, f_dim, h_dim, true,
            )?;
            if let Some(&idx) = target_map.get(&(l, "up_proj".to_string())) {
                let gt = &gpu_targets[idx];
                sess.launch_lora_bwd_batched(
                    &c.n2,
                    &d_dup,
                    &gt.a,
                    &gt.b,
                    &gt.ga,
                    &gt.gb,
                    &d_dn2,
                    &d_lora_mid,
                    seq_len,
                    gt.in_features,
                    gt.rank,
                    gt.out_features,
                    gt.scaling,
                )?;
            }
            sess.launch_rmsnorm_bwd(
                &c.x_mid,
                &lw.fnorm_w,
                &c.r2,
                &d_dn2,
                &d_dx_mid,
                seq_len,
                h_dim,
            )?;
            sess.launch_vec_add_inplace(&d_dx, &d_dx_mid, seq_len * h_dim)?;

            // Attention backward: o_proj -> Flash GQA bwd -> RoPE^-1 -> q/k/v -> attn_norm + residual.
            qlora_ext.launch_base_matmul_nt(
                sess, &d_dx_mid, &lw.wo, &d_dattn, seq_len, h_dim, q_dim, false,
            )?;
            if let Some(&idx) = target_map.get(&(l, "o_proj".to_string())) {
                let gt = &gpu_targets[idx];
                sess.launch_lora_bwd_batched(
                    &c.attn_ctx,
                    &d_dx_mid,
                    &gt.a,
                    &gt.b,
                    &gt.ga,
                    &gt.gb,
                    &d_dattn,
                    &d_lora_mid,
                    seq_len,
                    gt.in_features,
                    gt.rank,
                    gt.out_features,
                    gt.scaling,
                )?;
            }

            let need_qkv = l > start_layer
                || target_map.contains_key(&(l, "q_proj".to_string()))
                || target_map.contains_key(&(l, "k_proj".to_string()))
                || target_map.contains_key(&(l, "v_proj".to_string()));
            if !need_qkv {
                break;
            }

            sess.launch_gqa_flash_bwd(
                &c.q,
                &c.k,
                &c.v,
                &c.attn_ctx,
                &d_dattn,
                &c.lse,
                &d_dq,
                &d_dk,
                &d_dv,
                seq_len,
                num_q,
                num_kv,
                head_dim,
            )?;
            if head_dim >= 2 && head_dim % 2 == 0 {
                sess.launch_rope(&d_dq, seq_len, num_q, head_dim, lw.rope_theta, true)?;
                sess.launch_rope(&d_dk, seq_len, num_kv, head_dim, lw.rope_theta, true)?;
            }

            qlora_ext
                .launch_base_matmul_nt(sess, &d_dq, &lw.wq, &d_dn1, seq_len, q_dim, h_dim, false)?;
            if let Some(&idx) = target_map.get(&(l, "q_proj".to_string())) {
                let gt = &gpu_targets[idx];
                sess.launch_lora_bwd_batched(
                    &c.n1,
                    &d_dq,
                    &gt.a,
                    &gt.b,
                    &gt.ga,
                    &gt.gb,
                    &d_dn1,
                    &d_lora_mid,
                    seq_len,
                    gt.in_features,
                    gt.rank,
                    gt.out_features,
                    gt.scaling,
                )?;
            }
            qlora_ext
                .launch_base_matmul_nt(sess, &d_dk, &lw.wk, &d_dn1, seq_len, kv_dim, h_dim, true)?;
            if let Some(&idx) = target_map.get(&(l, "k_proj".to_string())) {
                let gt = &gpu_targets[idx];
                sess.launch_lora_bwd_batched(
                    &c.n1,
                    &d_dk,
                    &gt.a,
                    &gt.b,
                    &gt.ga,
                    &gt.gb,
                    &d_dn1,
                    &d_lora_mid,
                    seq_len,
                    gt.in_features,
                    gt.rank,
                    gt.out_features,
                    gt.scaling,
                )?;
            }
            qlora_ext
                .launch_base_matmul_nt(sess, &d_dv, &lw.wv, &d_dn1, seq_len, kv_dim, h_dim, true)?;
            if let Some(&idx) = target_map.get(&(l, "v_proj".to_string())) {
                let gt = &gpu_targets[idx];
                sess.launch_lora_bwd_batched(
                    &c.n1,
                    &d_dv,
                    &gt.a,
                    &gt.b,
                    &gt.ga,
                    &gt.gb,
                    &d_dn1,
                    &d_lora_mid,
                    seq_len,
                    gt.in_features,
                    gt.rank,
                    gt.out_features,
                    gt.scaling,
                )?;
            }
            sess.launch_rmsnorm_bwd(
                &c.x_in,
                &lw.anorm_w,
                &c.r1,
                &d_dn1,
                &d_dx_prev,
                seq_len,
                h_dim,
            )?;
            sess.launch_vec_add(&d_dx_prev, &d_dx_mid, &d_dx, seq_len * h_dim)?;
        }

        Ok(mean_loss)
    };

    // Pre-update diagnostic loss on fixed batch.
    let mut diag_before_sum = 0.0_f64;
    for s in &masked {
        diag_before_sum += run_sample_fwd_bwd(&mut sess, s, &gpu_targets, false)?;
    }
    let diag_loss_before = diag_before_sum / (masked.len().max(1) as f64);

    let train_t0 = std::time::Instant::now();
    let mut steps_executed = 0_usize;
    let mut step_tokens = 0_usize;
    while (global_step as usize) < cfg.steps {
        let sample = &masked[sampler_cursor % masked.len()];
        sampler_cursor += 1;
        step_tokens += sample.input_ids.len();
        let _step_loss = run_sample_fwd_bwd(&mut sess, sample, &gpu_targets, true)?;

        opt_step_t += 1;
        for gt in &gpu_targets {
            sess.launch_adamw_step(
                &gt.a,
                &gt.ga,
                &gt.ma,
                &gt.va,
                gt.in_features * gt.rank,
                cfg.lr as f32,
                0.9,
                0.95,
                1e-8,
                0.0,
                opt_step_t,
            )?;
            sess.launch_adamw_step(
                &gt.b,
                &gt.gb,
                &gt.mb,
                &gt.vb,
                gt.rank * gt.out_features,
                cfg.lr as f32,
                0.9,
                0.95,
                1e-8,
                0.0,
                opt_step_t,
            )?;
        }
        sess.sync()?;
        global_step += 1;
        steps_executed += 1;
    }
    let train_secs = train_t0.elapsed().as_secs_f64().max(1e-9);
    let step_ms = if steps_executed > 0 {
        (train_secs * 1000.0) / (steps_executed as f64)
    } else {
        0.0
    };
    let tok_per_s = (step_tokens as f64) / train_secs;

    // Post-update diagnostic loss on fixed batch.
    let mut diag_after_sum = 0.0_f64;
    for s in &masked {
        diag_after_sum += run_sample_fwd_bwd(&mut sess, s, &gpu_targets, false)?;
    }
    let diag_loss_after = diag_after_sum / (masked.len().max(1) as f64);

    // Download trained LoRA weights & AdamW moments from Apple GPU.
    let mut moments_map = BTreeMap::new();
    for (t, gt) in targets.iter_mut().zip(gpu_targets.iter()) {
        t.lora_a = sess.download_f32(&gt.a, gt.in_features * gt.rank)?;
        t.lora_b = sess.download_f32(&gt.b, gt.rank * gt.out_features)?;
        if t.lora_a.iter().any(|v| !v.is_finite()) || t.lora_b.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite Metal multi-layer LoRA weight detected",
            ));
        }
        if save_ckpt.is_some() {
            let pid_a = registry.key_to_id[&format!("{}.lora_a", t.canonical_key)];
            let pid_b = registry.key_to_id[&format!("{}.lora_b", t.canonical_key)];
            moments_map.insert(
                pid_a,
                ParamMomentState {
                    exp_avg: sess.download_f32(&gt.ma, gt.in_features * gt.rank)?,
                    exp_avg_sq: sess.download_f32(&gt.va, gt.in_features * gt.rank)?,
                },
            );
            moments_map.insert(
                pid_b,
                ParamMomentState {
                    exp_avg: sess.download_f32(&gt.mb, gt.rank * gt.out_features)?,
                    exp_avg_sq: sess.download_f32(&gt.vb, gt.rank * gt.out_features)?,
                },
            );
        }
    }

    if let Some(sp) = save_ckpt {
        let mut tensors = Vec::with_capacity(targets.len() * 2);
        for t in &targets {
            let pid_a = registry.key_to_id[&format!("{}.lora_a", t.canonical_key)];
            let pid_b = registry.key_to_id[&format!("{}.lora_b", t.canonical_key)];
            tensors.push((pid_a.0, t.lora_a.clone()));
            tensors.push((pid_b.0, t.lora_b.clone()));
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
            moments_map,
            opt_step_t,
            &ckpt_binding,
        )?;
    }

    let receipt_after = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-metal-lora-multi-train",
        None,
        Some(&cfg.run_id),
    )?;
    if receipt_before.base_sha256 != receipt_after.base_sha256 {
        return Err(CoreError::ArtifactVerify(
            "frozen base model SHA-256 mutated during Metal multi-layer LoRA training",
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
        magnitude_mode: if precision == MetalTrainPrecision::Nf4 {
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

    Ok(MultiLayerLoraReport {
        artifact_id: cfg.artifact_id.clone(),
        schema_version: TV_LORA_V2_SCHEMA.to_string(),
        base_model_id: model_id,
        base_sha256_before: receipt_before.base_sha256,
        base_sha256_after: receipt_after.base_sha256,
        bundle_sha256: bundle.bundle_sha256,
        registry_sha256: registry.registry_sha256,
        target_stats,
        start_step,
        steps_executed,
        end_step: global_step,
        supervised_tokens,
        diag_loss_before,
        diag_loss_after,
        attn_workspace_bytes,
        ce_chunk_tokens: ce_chunk_rows,
        peak_vram_alloc_bytes: sess.peak_allocated_bytes(),
        requested_grad_ckpt: scope.grad_checkpoint,
        effective_grad_ckpt: use_ckpt,
        cuda_sync_count: sess.sync_count(),
        host_rss_bytes: read_current_host_rss_bytes(),
        step_ms,
        tok_per_s,
        precision: precision.as_str().to_string(),
        base_weight_bytes,
        fp32_equiv_base_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
pub fn run_metal_multilayer_lora_training_with_scope(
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
        "native Metal multi-layer LoRA requires macOS/iOS built with --features metal",
    ))
}
