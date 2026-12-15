use super::cuda_impl::{CudaNcclCluster, load_masked_prx_dataset};
use super::{CudaDistributedMeshConfig, MultiGpuLoraDdpReport};
use crate::rsi_cuda_lora::{
    load_lora_resume_checkpoint_bound, save_lora_resume_checkpoint_bound_with_epoch,
};
use crate::rsi_lora_multi::{
    MultiLayerLoraConfig, MultiLayerLoraReport, MultiLayerLoraScope, MultiLayerLoraTarget,
    TV_LORA_V2_SCHEMA, TargetUpdateStat, build_multilayer_lora_binding_with_shard,
};
use crate::rsi_post_train::DeterministicParamRegistry;
use crate::rsi_sft::l2_diff;
use crate::shard_schedule::{
    GlobalShardSchedule, RemainderPolicy, SHARD_POLICY_VERSION, ShardScheduleState,
    WorldSizeResumePolicy, commit_generation_staging_dir, create_generation_staging_dir,
};
use std::{collections::BTreeMap, path::Path};
use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_cuda_core::{
    CudaBaseMatrix, CudaTrainBackwardSession, CudaTrainPrecision, CudaTrainQloraExt,
};
use tensvode_engine_sdk::{
    MultiLoraAdapterBundle, MultiLoraTargetEntry, compute_model_identity_receipt,
    load_local_model_engine,
};
use tensvode_finetune_qlora::FrozenNf4BaseMatrix;
use tensvode_optimizer_state::ParamMomentState;

struct LoraLayerW {
    norms: [u64; 2],
    eps: [f32; 2],
    projs: [CudaBaseMatrix; 7],
    qkv_bias: [u64; 3],
    rope_theta: f32,
}
struct RankLoraState {
    ext: CudaTrainQloraExt,
    layers: Vec<LoraLayerW>,
    bounds: Vec<u64>,
    caches: Vec<[u64; 13]>,
    sc: [u64; 25],
    targets: Vec<([u64; 10], usize, usize)>,
}

#[allow(clippy::too_many_arguments)]
fn proj_fwd(
    sess: &CudaTrainBackwardSession,
    st: &RankLoraState,
    tmap: &BTreeMap<(usize, &str), usize>,
    prec: CudaTrainPrecision,
    li: usize,
    name: &str,
    d_x: u64,
    d_w: CudaBaseMatrix,
    d_b: u64,
    d_out: u64,
    seq: u32,
    in_d: u32,
    out_d: u32,
    rank: u32,
    scale: f32,
) -> CoreResult<()> {
    if let Some(&ti) = tmap.get(&(li, name)) {
        let tb = st.targets[ti].0;
        st.ext.launch_lora_fwd_batched_base(
            sess, d_x, d_w, tb[0], tb[1], st.sc[24], d_out, seq, in_d, out_d, rank, scale,
        )?;
        if d_b != 0 {
            sess.launch_matmul_f32(st.sc[0], d_b, 0, d_out, seq, 1, out_d, true)?;
        }
    } else {
        st.ext.launch_base_matmul_nn(
            sess,
            d_x,
            d_w,
            if prec == CudaTrainPrecision::Fp32 {
                d_b
            } else {
                0
            },
            d_out,
            seq,
            in_d,
            out_d,
            false,
        )?;
        if d_b != 0 && prec != CudaTrainPrecision::Fp32 {
            sess.launch_matmul_f32(st.sc[0], d_b, 0, d_out, seq, 1, out_d, true)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn proj_bwd(
    sess: &CudaTrainBackwardSession,
    st: &RankLoraState,
    tmap: &BTreeMap<(usize, &str), usize>,
    li: usize,
    name: &str,
    d_x: u64,
    d_w: CudaBaseMatrix,
    d_g: u64,
    d_dx: u64,
    accum: bool,
    seq: u32,
    in_d: u32,
    out_d: u32,
    rank: u32,
    scale: f32,
) -> CoreResult<()> {
    if let Some(&ti) = tmap.get(&(li, name)) {
        let tb = st.targets[ti].0;
        let dst = if d_dx == 0 {
            0
        } else if accum {
            st.sc[15]
        } else {
            d_dx
        };
        st.ext.launch_lora_bwd_batched_base(
            sess, d_x, d_w, tb[0], tb[1], d_g, st.sc[24], tb[2], tb[3], dst, seq, in_d, out_d,
            rank, scale,
        )?;
        if accum && d_dx != 0 {
            sess.launch_vec_add_f32(d_dx, st.sc[15], d_dx, seq * in_d)?;
        }
    } else if d_dx != 0 {
        st.ext
            .launch_base_matmul_nt(sess, d_g, d_w, d_dx, seq, in_d, out_d, accum)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn lora_fwd_layer(
    sess: &CudaTrainBackwardSession,
    st: &RankLoraState,
    tmap: &BTreeMap<(usize, &str), usize>,
    prec: CudaTrainPrecision,
    li: usize,
    seq: u32,
    d_in: u64,
    d_out: u64,
    lc: &[u64; 13],
    dims: [u32; 7],
    rank: u32,
    scale: f32,
) -> CoreResult<()> {
    let ([h, q, kv, f, nq, nkv, hd], lw) = (dims, &st.layers[li]);
    sess.launch_rmsnorm_fwd(d_in, lw.norms[0], lc[0], lc[1], seq, h, lw.eps[0])?;
    proj_fwd(
        sess,
        st,
        tmap,
        prec,
        li,
        "q_proj",
        lc[0],
        lw.projs[0],
        lw.qkv_bias[0],
        lc[2],
        seq,
        h,
        q,
        rank,
        scale,
    )?;
    proj_fwd(
        sess,
        st,
        tmap,
        prec,
        li,
        "k_proj",
        lc[0],
        lw.projs[1],
        lw.qkv_bias[1],
        lc[3],
        seq,
        h,
        kv,
        rank,
        scale,
    )?;
    proj_fwd(
        sess,
        st,
        tmap,
        prec,
        li,
        "v_proj",
        lc[0],
        lw.projs[2],
        lw.qkv_bias[2],
        lc[4],
        seq,
        h,
        kv,
        rank,
        scale,
    )?;
    sess.launch_rope_f32(lc[2], lc[2], seq, nq, hd, lw.rope_theta, false)?;
    sess.launch_rope_f32(lc[3], lc[3], seq, nkv, hd, lw.rope_theta, false)?;
    sess.launch_gqa_flash_fwd(
        lc[2],
        lc[3],
        lc[4],
        lc[6],
        lc[5],
        seq,
        nq,
        nkv,
        hd,
        1.0_f32 / (hd as f32).sqrt(),
    )?;
    proj_fwd(
        sess,
        st,
        tmap,
        prec,
        li,
        "o_proj",
        lc[6],
        lw.projs[3],
        0,
        lc[7],
        seq,
        q,
        h,
        rank,
        scale,
    )?;
    sess.launch_vec_add_f32(lc[7], d_in, lc[7], seq * h)?;
    sess.launch_rmsnorm_fwd(lc[7], lw.norms[1], lc[8], lc[9], seq, h, lw.eps[1])?;
    proj_fwd(
        sess,
        st,
        tmap,
        prec,
        li,
        "gate_proj",
        lc[8],
        lw.projs[4],
        0,
        lc[10],
        seq,
        h,
        f,
        rank,
        scale,
    )?;
    proj_fwd(
        sess,
        st,
        tmap,
        prec,
        li,
        "up_proj",
        lc[8],
        lw.projs[5],
        0,
        lc[11],
        seq,
        h,
        f,
        rank,
        scale,
    )?;
    sess.launch_swiglu_fwd(lc[10], lc[11], lc[12], seq * f)?;
    proj_fwd(
        sess,
        st,
        tmap,
        prec,
        li,
        "down_proj",
        lc[12],
        lw.projs[6],
        0,
        d_out,
        seq,
        f,
        h,
        rank,
        scale,
    )?;
    sess.launch_vec_add_f32(d_out, lc[7], d_out, seq * h)
}

#[allow(clippy::too_many_arguments)]
fn lora_run_sample_unnorm(
    sess: &CudaTrainBackwardSession,
    st: &RankLoraState,
    tmap: &BTreeMap<(usize, &str), usize>,
    prec: CudaTrainPrecision,
    grad_ckpt: bool,
    fn_eps: f32,
    ce_chunk: usize,
    dims: [u32; 7],
    v_dim: usize,
    rank: u32,
    scale: f32,
    x0: &[f32],
    tgts_i32: &[i32],
    do_bwd: bool,
    hloss: &mut [f32],
) -> CoreResult<f64> {
    let ([h, q, kv, f, nq, nkv, hd], na, sl, seq) =
        (dims, st.layers.len(), tgts_i32.len(), tgts_i32.len() as u32);
    sess.upload_f32(st.bounds[0], x0)?;
    sess.upload_i32(st.sc[3], tgts_i32)?;
    for li in 0..na {
        lora_fwd_layer(
            sess,
            st,
            tmap,
            prec,
            li,
            seq,
            st.bounds[li],
            st.bounds[li + 1],
            &st.caches[if grad_ckpt { 0 } else { li }],
            dims,
            rank,
            scale,
        )?;
    }
    sess.launch_rmsnorm_fwd(st.bounds[na], st.sc[1], st.sc[4], st.sc[5], seq, h, fn_eps)?;
    let (mut loss_sum, mut off) = (0.0_f64, 0_usize);
    while off < sl {
        let ch = (sl - off).min(ce_chunk);
        let (fh_o, t_o, dfh_o) = (
            st.sc[4] + ((off * h as usize * 4) as u64),
            st.sc[3] + ((off * 4) as u64),
            st.sc[9] + ((off * h as usize * 4) as u64),
        );
        sess.launch_matmul_f32(
            fh_o,
            st.sc[2],
            0,
            st.sc[6],
            ch as u32,
            h,
            v_dim as u32,
            false,
        )?;
        sess.launch_chunked_ce_fwd_bwd(
            st.sc[6],
            t_o,
            st.sc[7],
            st.sc[8],
            ch as u32,
            v_dim as u32,
            1.0_f32,
        )?;
        sess.download_f32(st.sc[8], &mut hloss[..ch])?;
        loss_sum += hloss[..ch].iter().map(|&v| f64::from(v)).sum::<f64>();
        if do_bwd {
            sess.launch_matmul_nt_f32(
                st.sc[7],
                st.sc[2],
                dfh_o,
                ch as u32,
                h,
                v_dim as u32,
                false,
            )?;
        }
        off += ch;
    }
    if !do_bwd {
        return Ok(loss_sum);
    }
    sess.launch_rmsnorm_bwd(
        st.bounds[na],
        st.sc[1],
        st.sc[5],
        st.sc[9],
        st.sc[10],
        seq,
        h,
    )?;
    let attn_scale = 1.0_f32 / (hd as f32).sqrt();
    for li in (0..na).rev() {
        let (lw, lc) = (&st.layers[li], &st.caches[if grad_ckpt { 0 } else { li }]);
        if grad_ckpt {
            lora_fwd_layer(
                sess,
                st,
                tmap,
                prec,
                li,
                seq,
                st.bounds[li],
                st.bounds[li + 1],
                lc,
                dims,
                rank,
                scale,
            )?;
        }
        proj_bwd(
            sess,
            st,
            tmap,
            li,
            "down_proj",
            lc[12],
            lw.projs[6],
            st.sc[10],
            st.sc[11],
            false,
            seq,
            f,
            h,
            rank,
            scale,
        )?;
        sess.launch_swiglu_bwd(lc[10], lc[11], st.sc[11], st.sc[12], st.sc[13], seq * f)?;
        proj_bwd(
            sess,
            st,
            tmap,
            li,
            "gate_proj",
            lc[8],
            lw.projs[4],
            st.sc[12],
            st.sc[14],
            false,
            seq,
            h,
            f,
            rank,
            scale,
        )?;
        proj_bwd(
            sess,
            st,
            tmap,
            li,
            "up_proj",
            lc[8],
            lw.projs[5],
            st.sc[13],
            st.sc[14],
            true,
            seq,
            h,
            f,
            rank,
            scale,
        )?;
        sess.launch_rmsnorm_bwd(lc[7], lw.norms[1], lc[9], st.sc[14], st.sc[16], seq, h)?;
        sess.launch_vec_add_f32(st.sc[16], st.sc[10], st.sc[16], seq * h)?;
        let need_qkv = li > 0
            || tmap.contains_key(&(li, "q_proj"))
            || tmap.contains_key(&(li, "k_proj"))
            || tmap.contains_key(&(li, "v_proj"));
        proj_bwd(
            sess,
            st,
            tmap,
            li,
            "o_proj",
            lc[6],
            lw.projs[3],
            st.sc[16],
            if need_qkv { st.sc[17] } else { 0 },
            false,
            seq,
            q,
            h,
            rank,
            scale,
        )?;
        if !need_qkv {
            break;
        }
        sess.launch_gqa_flash_bwd(
            lc[2], lc[3], lc[4], lc[6], lc[5], st.sc[18], st.sc[17], st.sc[19], st.sc[20],
            st.sc[21], seq, nq, nkv, hd, attn_scale,
        )?;
        sess.launch_rope_f32(st.sc[19], st.sc[19], seq, nq, hd, lw.rope_theta, true)?;
        sess.launch_rope_f32(st.sc[20], st.sc[20], seq, nkv, hd, lw.rope_theta, true)?;
        sess.zero_device_f32(st.sc[22], (seq * h) as usize)?;
        let dx_qkv = if li > 0 { st.sc[22] } else { 0 };
        proj_bwd(
            sess,
            st,
            tmap,
            li,
            "q_proj",
            lc[0],
            lw.projs[0],
            st.sc[19],
            dx_qkv,
            true,
            seq,
            h,
            q,
            rank,
            scale,
        )?;
        proj_bwd(
            sess,
            st,
            tmap,
            li,
            "k_proj",
            lc[0],
            lw.projs[1],
            st.sc[20],
            dx_qkv,
            true,
            seq,
            h,
            kv,
            rank,
            scale,
        )?;
        proj_bwd(
            sess,
            st,
            tmap,
            li,
            "v_proj",
            lc[0],
            lw.projs[2],
            st.sc[21],
            dx_qkv,
            true,
            seq,
            h,
            kv,
            rank,
            scale,
        )?;
        if li > 0 {
            sess.launch_rmsnorm_bwd(
                st.bounds[li],
                lw.norms[0],
                lc[1],
                st.sc[22],
                st.sc[23],
                seq,
                h,
            )?;
            sess.launch_vec_add_f32(st.sc[23], st.sc[16], st.sc[10], seq * h)?;
        }
    }
    Ok(loss_sum)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_cuda_multi_gpu_lora_ddp_impl(
    model_dir: &Path,
    dataset_path: &Path,
    manifest_path: Option<&Path>,
    out_dir: &Path,
    cfg: &MultiLayerLoraConfig,
    scope: &MultiLayerLoraScope,
    mesh_cfg: &CudaDistributedMeshConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<MultiGpuLoraDdpReport> {
    if cfg.rank == 0
        || cfg.steps == 0
        || !cfg.lr.is_finite()
        || cfg.lr <= 0.0
        || mesh_cfg.world_size < 2
    {
        return Err(CoreError::Config(
            "CUDA multi-GPU LoRA DDP requires world_size>=2, rank>=1, steps>=1, lr>0",
        ));
    }
    // TV-28: Multi-GPU LoRA DDP implements pure DP only; strictly fail closed on tp/cp/ep > 1!
    let requested_topology = mesh_cfg.requested_topology_spec();
    let actual_topology = mesh_cfg.require_dp_only("lora")?;
    let prec = CudaTrainPrecision::parse_str(if cfg.precision.is_empty() {
        "fp32"
    } else {
        &cfg.precision
    })?;
    let mut cluster = CudaNcclCluster::open(mesh_cfg)?;
    let (ds_sha, masked, supervised_tokens) =
        load_masked_prx_dataset(model_dir, dataset_path, manifest_path, cfg.max_seq_len)?;
    let model_id = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("hf-model")
        .to_string();
    let receipt_before = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-cuda-lora-ddp",
        None,
        Some(&cfg.run_id),
    )?;
    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    if model.gqa_blocks.is_empty() {
        return Err(CoreError::Config(
            "CUDA multi-GPU LoRA DDP requires >= 1 GQA layer",
        ));
    }

    let (num_layers, start_layer) = (
        model.gqa_blocks.len(),
        scope.resolve_start_layer(model.gqa_blocks.len()),
    );
    let (num_active, use_grad_ckpt) = (
        num_layers - start_layer,
        scope.grad_checkpoint || (num_layers - start_layer) > 2,
    );
    let (h_dim, v_dim, num_q, num_kv, head_dim) = (
        model.config.hidden_dim,
        model.config.vocab_size,
        model.config.num_q_heads,
        model.config.num_kv_heads,
        model.config.head_dim,
    );
    let (q_dim, kv_dim, f_dim) = (
        num_q * head_dim,
        num_kv * head_dim,
        model.gqa_blocks[start_layer].3.gate_proj.out_features,
    );
    let dims = [
        h_dim as u32,
        q_dim as u32,
        kv_dim as u32,
        f_dim as u32,
        num_q as u32,
        num_kv as u32,
        head_dim as u32,
    ];
    let (rank, scaling) = (cfg.rank, cfg.alpha / (cfg.rank as f32));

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
    let (mut ctx, mut prefix_hiddens, mut max_seq) = (
        ExecutionContext::eager(),
        Vec::with_capacity(masked.len()),
        1_usize,
    );
    for sample in &masked {
        let sl = sample.input_ids.len();
        max_seq = max_seq.max(sl);
        let mut x = model.embedding.forward(
            &sample
                .input_ids
                .iter()
                .map(|&id| TokenId(id))
                .collect::<Vec<_>>(),
        )?;
        for (n1, attn, n2, ffn) in &model.gqa_blocks[..start_layer] {
            let (ao, _, _) = attn.forward_with_kv(
                &n1.forward(&x, cpu_be.as_ref(), &mut ctx)?,
                sl,
                0,
                &[],
                &[],
                true,
                cpu_be.as_ref(),
                &mut ctx,
            )?;
            for (d, &a) in x.iter_mut().zip(ao.iter()) {
                *d += a;
            }
            let fo = ffn.forward(
                &n2.forward(&x, cpu_be.as_ref(), &mut ctx)?,
                sl,
                cpu_be.as_ref(),
                &mut ctx,
            )?;
            for (d, &fv) in x.iter_mut().zip(fo.iter()) {
                *d += fv;
            }
        }
        prefix_hiddens.push((
            x,
            sample
                .target_ids
                .iter()
                .map(|o| o.map_or(-1_i32, |v| v as i32))
                .collect::<Vec<_>>(),
            sample.supervised_tokens,
        ));
    }

    let (mut targets, mut reg_keys, mut rng_s) =
        (Vec::new(), Vec::new(), cfg.seed ^ 0x5456_4D4C_4F52_4132_u64);
    for (l, (_, gqa, _, ffn)) in model.gqa_blocks.iter().enumerate().skip(start_layer) {
        for proj in &scope.target_projs {
            let (in_f, out_f) = match proj.as_str() {
                "q_proj" => (gqa.q_proj.in_features, gqa.q_proj.out_features),
                "k_proj" => (gqa.k_proj.in_features, gqa.k_proj.out_features),
                "v_proj" => (gqa.v_proj.in_features, gqa.v_proj.out_features),
                "o_proj" => (gqa.o_proj.in_features, gqa.o_proj.out_features),
                "gate_proj" => (ffn.gate_proj.in_features, ffn.gate_proj.out_features),
                "up_proj" => (ffn.up_proj.in_features, ffn.up_proj.out_features),
                "down_proj" => (ffn.down_proj.in_features, ffn.down_proj.out_features),
                _ => return Err(CoreError::Config("unsupported LoRA projection")),
            };
            let ckey = format!("gqa_blocks.{l}.{proj}");
            reg_keys.extend([format!("{ckey}.lora_a"), format!("{ckey}.lora_b")]);
            let bound = 1.0_f32 / (in_f.max(1) as f32).sqrt();
            let lora_a = (0..in_f * rank)
                .map(|_| {
                    rng_s = rng_s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let z = ((rng_s ^ (rng_s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                        ^ (rng_s >> 27))
                        .wrapping_mul(0x94D0_49BB_1331_11EB);
                    ((((z ^ (z >> 31)) >> 40) as f32) / ((1_u32 << 24) as f32) * 2.0 - 1.0) * bound
                })
                .collect();
            targets.push(MultiLayerLoraTarget {
                layer_idx: l,
                proj_name: proj.clone(),
                canonical_key: ckey,
                in_features: in_f,
                out_features: out_f,
                rank,
                alpha: cfg.alpha,
                scaling,
                lora_a,
                lora_b: vec![0.0_f32; rank * out_f],
            });
        }
    }
    let registry = DeterministicParamRegistry::from_canonical_keys(&reg_keys);
    let remainder_policy = RemainderPolicy::PadMasked;
    let ckpt_binding = build_multilayer_lora_binding_with_shard(
        cfg,
        &registry,
        &targets,
        Some((mesh_cfg.world_size, SHARD_POLICY_VERSION, remainder_policy)),
    );
    let mut init_m: Vec<[Vec<f32>; 4]> = targets
        .iter()
        .map(|t| {
            [
                vec![0.0; t.lora_a.len()],
                vec![0.0; t.lora_a.len()],
                vec![0.0; t.lora_b.len()],
                vec![0.0; t.lora_b.len()],
            ]
        })
        .collect();
    let (mut global_step, mut shard_sched) = (
        0_u64,
        GlobalShardSchedule::new(
            prefix_hiddens.len(),
            mesh_cfg.world_size,
            cfg.seed,
            &ds_sha,
            remainder_policy,
        )?,
    );
    if let Some(rp) = resume_ckpt {
        let loaded = load_lora_resume_checkpoint_bound(
            rp,
            &receipt_before.base_sha256,
            &ds_sha,
            &ckpt_binding,
        )?;
        global_step = loaded.inner.global_step;
        let saved_state = ShardScheduleState {
            global_cursor: loaded.inner.sampler_cursor,
            epoch: loaded.inner.epoch,
            in_epoch_cursor: loaded.inner.sampler_cursor % prefix_hiddens.len(),
            world_size: mesh_cfg.world_size,
            shard_policy_version: SHARD_POLICY_VERSION,
            remainder_policy,
        };
        shard_sched = GlobalShardSchedule::resume_from_state(
            prefix_hiddens.len(),
            mesh_cfg.world_size,
            cfg.seed,
            &ds_sha,
            &saved_state,
            WorldSizeResumePolicy::FailClosed,
        )?;
        for (i, t) in targets.iter_mut().enumerate() {
            let (pa, pb) = (
                registry.key_to_id[&format!("{}.lora_a", t.canonical_key)],
                registry.key_to_id[&format!("{}.lora_b", t.canonical_key)],
            );
            t.lora_a.clone_from(
                loaded
                    .inner
                    .master_weights
                    .get(&pa)
                    .ok_or(CoreError::ArtifactCorrupted("missing LoRA A"))?,
            );
            t.lora_b.clone_from(
                loaded
                    .inner
                    .master_weights
                    .get(&pb)
                    .ok_or(CoreError::ArtifactCorrupted("missing LoRA B"))?,
            );
            if let Some(m) = loaded.inner.optimizer.moments.get(&pa) {
                init_m[i][0].copy_from_slice(&m.exp_avg);
                init_m[i][1].copy_from_slice(&m.exp_avg_sq);
            }
            if let Some(m) = loaded.inner.optimizer.moments.get(&pb) {
                init_m[i][2].copy_from_slice(&m.exp_avg);
                init_m[i][3].copy_from_slice(&m.exp_avg_sq);
            }
        }
    }
    let start_step = global_step;
    let init_weights: Vec<(Vec<f32>, Vec<f32>)> = targets
        .iter()
        .map(|t| (t.lora_a.clone(), t.lora_b.clone()))
        .collect();
    let tmap: BTreeMap<(usize, &str), usize> = targets
        .iter()
        .enumerate()
        .map(|(i, t)| ((t.layer_idx - start_layer, t.proj_name.as_str()), i))
        .collect();

    let (ce_chunk, cache_slots, local_n) = (
        ((128 * 1024 * 1024) / (2 * v_dim.max(1) * 4))
            .max(1)
            .min(max_seq),
        if use_grad_ckpt { 1 } else { num_active },
        cluster.local_ranks(),
    );
    let (mut base_weight_bytes, mut fp32_equiv_base_bytes, mut rank_states) =
        (0_usize, 0_usize, Vec::with_capacity(local_n));
    let (hb, sb, qb, kvb, fb, lseb) = (
        max_seq * h_dim * 4,
        max_seq * 4,
        max_seq * q_dim * 4,
        max_seq * kv_dim * 4,
        max_seq * f_dim * 4,
        num_q * max_seq * 4,
    );
    for r in 0..local_n {
        cluster.guards[r].bind()?;
        let ext = CudaTrainQloraExt::new(&cluster.sessions[r])?;
        let (mut r_bw, mut r_fp32, mut layers) = (0_usize, 0_usize, Vec::with_capacity(num_active));
        for (anorm, gqa, fnorm, ffn) in model.gqa_blocks.iter().skip(start_layer) {
            cluster.guards[r].bind()?;
            let s = &mut cluster.sessions[r];
            let d_an = s.alloc_managed(anorm.weight.len() * 4)?;
            s.upload_f32(d_an, &anorm.weight)?;
            let d_fn = s.alloc_managed(fnorm.weight.len() * 4)?;
            s.upload_f32(d_fn, &fnorm.weight)?;
            let src: [(&[f32], usize, usize); 7] = [
                (
                    &gqa.q_proj.weight,
                    gqa.q_proj.in_features,
                    gqa.q_proj.out_features,
                ),
                (
                    &gqa.k_proj.weight,
                    gqa.k_proj.in_features,
                    gqa.k_proj.out_features,
                ),
                (
                    &gqa.v_proj.weight,
                    gqa.v_proj.in_features,
                    gqa.v_proj.out_features,
                ),
                (
                    &gqa.o_proj.weight,
                    gqa.o_proj.in_features,
                    gqa.o_proj.out_features,
                ),
                (
                    &ffn.gate_proj.weight,
                    ffn.gate_proj.in_features,
                    ffn.gate_proj.out_features,
                ),
                (
                    &ffn.up_proj.weight,
                    ffn.up_proj.in_features,
                    ffn.up_proj.out_features,
                ),
                (
                    &ffn.down_proj.weight,
                    ffn.down_proj.in_features,
                    ffn.down_proj.out_features,
                ),
            ];
            let mut projs = [CudaBaseMatrix::Fp32(0); 7];
            for (mi, &(w, inf, outf)) in src.iter().enumerate() {
                r_fp32 += w.len() * 4;
                let (m, b) = if prec == CudaTrainPrecision::Nf4 {
                    let q = FrozenNf4BaseMatrix::quantize_from_f32(w, inf, outf, 32)?;
                    CudaTrainQloraExt::upload_nf4_base_matrix(
                        s,
                        &q.packed_nibbles,
                        &q.quant_block_scales,
                        q.super_scale,
                        q.block_size,
                    )?
                } else {
                    CudaTrainQloraExt::upload_dense_base_matrix(s, w, prec)?
                };
                r_bw += b;
                projs[mi] = m;
            }
            let mut qkv_bias = [0_u64; 3];
            for (bi, opt) in [&gqa.q_bias, &gqa.k_bias, &gqa.v_bias]
                .into_iter()
                .enumerate()
            {
                if let Some(b) = opt {
                    let p = s.alloc_managed(b.len() * 4)?;
                    s.upload_f32(p, b)?;
                    qkv_bias[bi] = p;
                }
            }
            layers.push(LoraLayerW {
                norms: [d_an, d_fn],
                eps: [anorm.eps, fnorm.eps],
                projs,
                qkv_bias,
                rope_theta: gqa.rope_theta,
            });
        }
        if r == 0 {
            base_weight_bytes = r_bw;
            fp32_equiv_base_bytes = r_fp32;
        }
        let mut bounds = Vec::with_capacity(num_active + 1);
        for _ in 0..=num_active {
            bounds.push(cluster.alloc_on_rank(r, hb)?);
        }
        let mut caches = Vec::with_capacity(cache_slots);
        for _ in 0..cache_slots {
            caches.push(
                cluster.alloc_arr(r, [hb, sb, qb, kvb, kvb, lseb, qb, hb, hb, sb, fb, fb, fb])?,
            );
        }
        let sc = cluster.alloc_arr(
            r,
            [
                sb,
                model.final_norm.weight.len() * 4,
                model.heads.lm_head.weight.len() * 4,
                sb,
                hb,
                sb,
                ce_chunk * v_dim * 4,
                ce_chunk * v_dim * 4,
                ce_chunk * 4,
                hb,
                hb,
                fb,
                fb,
                fb,
                hb,
                hb,
                hb,
                qb,
                lseb,
                qb,
                kvb,
                kvb,
                hb,
                hb,
                max_seq * rank * 4,
            ],
        )?;
        cluster.sessions[r].upload_f32(sc[0], &vec![1.0_f32; max_seq])?;
        cluster.sessions[r].upload_f32(sc[1], &model.final_norm.weight)?;
        cluster.sessions[r].upload_f32(sc[2], &model.heads.lm_head.weight)?;
        let mut tbufs = Vec::with_capacity(targets.len());
        for (i, t) in targets.iter().enumerate() {
            let (ab, bb) = (t.lora_a.len() * 4, t.lora_b.len() * 4);
            let tb = cluster.alloc_arr(r, [ab, bb, ab, bb, ab, bb, ab, ab, bb, bb])?;
            let s = &cluster.sessions[r];
            s.upload_f32(tb[0], &t.lora_a)?;
            s.upload_f32(tb[1], &t.lora_b)?;
            s.upload_f32(tb[6], &init_m[i][0])?;
            s.upload_f32(tb[7], &init_m[i][1])?;
            s.upload_f32(tb[8], &init_m[i][2])?;
            s.upload_f32(tb[9], &init_m[i][3])?;
            tbufs.push((tb, t.in_features, t.out_features));
        }
        rank_states.push(RankLoraState {
            ext,
            layers,
            bounds,
            caches,
            sc,
            targets: tbufs,
        });
    }

    let world = mesh_cfg.world_size;
    let rank_ids: Vec<usize> = if mesh_cfg.nccl_unique_id.is_some() {
        vec![mesh_cfg.rank]
    } else {
        (0..world).collect()
    };
    let mut hloss = vec![0.0_f32; ce_chunk];
    let eval_diag = |sess: &CudaTrainBackwardSession,
                     st: &RankLoraState,
                     hloss: &mut [f32]|
     -> CoreResult<f64> {
        let mut sum = 0.0_f64;
        for (x0, tgts_i32, sup) in &prefix_hiddens {
            sum += lora_run_sample_unnorm(
                sess,
                st,
                &tmap,
                prec,
                use_grad_ckpt,
                model.final_norm.eps,
                ce_chunk,
                dims,
                v_dim,
                rank as u32,
                scaling,
                x0,
                tgts_i32,
                false,
                hloss,
            )? / ((*sup).max(1) as f64);
        }
        Ok(sum / (prefix_hiddens.len().max(1) as f64))
    };
    let diag_loss_before = eval_diag(&cluster.sessions[0], &rank_states[0], &mut hloss)?;
    let mut hgrads: Vec<(Vec<f32>, Vec<f32>)> = targets
        .iter()
        .map(|t| (vec![0.0; t.lora_a.len()], vec![0.0; t.lora_b.len()]))
        .collect();
    let (beta1, beta2, eps) = (0.9_f32, 0.999_f32, 1e-8_f32);
    let (mut steps_executed, mut tokens_processed, mut nccl_allreduce_calls) =
        (0_usize, 0_usize, 0_u64);
    let train_t0 = std::time::Instant::now();
    while (global_step as usize) < cfg.steps {
        // TV-23: Global deterministic per-epoch shard assignment with PadMasked remainder slots
        // (zero local wrap-around double-weighting; padded slots contribute 0 tokens & 0 grads!).
        let step_assign = shard_sched.next_step_assignments()?;
        let (mut local_stats, mut pre_votes) =
            (Vec::with_capacity(local_n), Vec::with_capacity(local_n));
        for r in 0..local_n {
            let (gr, sess) = (rank_ids[r], &cluster.sessions[r]);
            for &(tb, inf, outf) in &rank_states[r].targets {
                sess.zero_device_f32(tb[2], inf * rank)?;
                sess.zero_device_f32(tb[3], rank * outf)?;
            }
            let (mut l_loss, mut l_sup) = (0.0_f64, 0_usize);
            if let Some(sample_idx) = step_assign[gr] {
                let (x0, tgts_i32, sup) = &prefix_hiddens[sample_idx];
                l_loss = lora_run_sample_unnorm(
                    sess,
                    &rank_states[r],
                    &tmap,
                    prec,
                    use_grad_ckpt,
                    model.final_norm.eps,
                    ce_chunk,
                    dims,
                    v_dim,
                    rank as u32,
                    scaling,
                    x0,
                    tgts_i32,
                    true,
                    &mut hloss,
                )?;
                l_sup = *sup;
                tokens_processed += tgts_i32.len();
            }
            sess.sync_stream()?;
            local_stats.push([l_loss, l_sup as f64]);
            pre_votes.push(u32::from(l_loss.is_finite()));
        }
        let (red_stats, pre_ok) = (
            cluster.all_reduce_stats_f64(&local_stats)?,
            cluster.all_reduce_vote_min_u32(&pre_votes)?,
        );
        nccl_allreduce_calls += 2;
        let g_toks = red_stats[0][1];
        if g_toks <= 0.0 {
            return Err(CoreError::NumericalFault(
                "CUDA multi-GPU LoRA DDP global supervised tokens == 0 (N09)",
            ));
        }
        let inv_g = (1.0_f64 / g_toks) as f32;
        for ti in 0..targets.len() {
            let (ga_s, ga_r): (Vec<u64>, Vec<u64>) = rank_states
                .iter()
                .map(|s| (s.targets[ti].0[2], s.targets[ti].0[4]))
                .unzip();
            let (gb_s, gb_r): (Vec<u64>, Vec<u64>) = rank_states
                .iter()
                .map(|s| (s.targets[ti].0[3], s.targets[ti].0[5]))
                .unzip();
            cluster.all_reduce_device_f32(&ga_s, &ga_r, targets[ti].lora_a.len())?;
            cluster.all_reduce_device_f32(&gb_s, &gb_r, targets[ti].lora_b.len())?;
            nccl_allreduce_calls += 2;
        }
        let (mut g_sq, mut post_votes) = (0.0_f64, Vec::with_capacity(local_n));
        for r in 0..local_n {
            let mut fin = pre_ok[r] == 1;
            for (ti, &(tb, _, _)) in rank_states[r].targets.iter().enumerate() {
                cluster.sessions[r].download_f32(tb[4], &mut hgrads[ti].0)?;
                cluster.sessions[r].download_f32(tb[5], &mut hgrads[ti].1)?;
                for &g in hgrads[ti].0.iter().chain(hgrads[ti].1.iter()) {
                    if !g.is_finite() {
                        fin = false;
                        break;
                    }
                    if r == 0 {
                        let gs = f64::from(g * inv_g);
                        g_sq += gs * gs;
                    }
                }
            }
            post_votes.push(u32::from(fin));
        }
        nccl_allreduce_calls += 1;
        if cluster.all_reduce_vote_min_u32(&post_votes)?[0] == 0 {
            return Err(CoreError::NumericalFault(
                "non-finite multi-GPU LoRA grad after NCCL AllReduce (N09)",
            ));
        }
        let g_norm = g_sq.sqrt();
        let (clip_scale, t) = (
            if g_norm > 1.0 {
                inv_g * ((1.0 / g_norm) as f32)
            } else {
                inv_g
            },
            (global_step + 1) as i32,
        );
        let (ib1, ib2) = (1.0 / (1.0 - beta1.powi(t)), 1.0 / (1.0 - beta2.powi(t)));
        for r in 0..local_n {
            for &(tb, inf, outf) in &rank_states[r].targets {
                cluster.sessions[r].launch_adamw_step_f32(
                    tb[0],
                    tb[4],
                    tb[6],
                    tb[7],
                    (inf * rank) as u32,
                    cfg.lr as f32,
                    beta1,
                    beta2,
                    eps,
                    0.0,
                    ib1,
                    ib2,
                    clip_scale,
                )?;
                cluster.sessions[r].launch_adamw_step_f32(
                    tb[1],
                    tb[5],
                    tb[8],
                    tb[9],
                    (rank * outf) as u32,
                    cfg.lr as f32,
                    beta1,
                    beta2,
                    eps,
                    0.0,
                    ib1,
                    ib2,
                    clip_scale,
                )?;
            }
        }
        cluster.sync_all_compute()?;
        global_step += 1;
        steps_executed += 1;
    }
    let (train_secs, diag_loss_after) = (
        train_t0.elapsed().as_secs_f64(),
        eval_diag(&cluster.sessions[0], &rank_states[0], &mut hloss)?,
    );

    // TV-22: Download per-rank flat adapter weights and verify cross-process consistency GLOBALLY via NCCL!
    let mut per_rank_flat = vec![Vec::new(); local_n];
    for (ti, t) in targets.iter_mut().enumerate() {
        let tb0 = rank_states[0].targets[ti].0;
        cluster.sessions[0].download_f32(tb0[0], &mut t.lora_a)?;
        cluster.sessions[0].download_f32(tb0[1], &mut t.lora_b)?;
        per_rank_flat[0].extend_from_slice(&t.lora_a);
        per_rank_flat[0].extend_from_slice(&t.lora_b);
        if save_ckpt.is_some() {
            cluster.sessions[0].download_f32(tb0[6], &mut init_m[ti][0])?;
            cluster.sessions[0].download_f32(tb0[7], &mut init_m[ti][1])?;
            cluster.sessions[0].download_f32(tb0[8], &mut init_m[ti][2])?;
            cluster.sessions[0].download_f32(tb0[9], &mut init_m[ti][3])?;
        }
        for r in 1..local_n {
            let (mut ra, mut rb) = (vec![0.0_f32; t.lora_a.len()], vec![0.0_f32; t.lora_b.len()]);
            cluster.sessions[r].download_f32(rank_states[r].targets[ti].0[0], &mut ra)?;
            cluster.sessions[r].download_f32(rank_states[r].targets[ti].0[1], &mut rb)?;
            per_rank_flat[r].extend_from_slice(&ra);
            per_rank_flat[r].extend_from_slice(&rb);
        }
    }
    let global_parity = cluster.verify_global_weights_consistency(world, &per_rank_flat)?;
    let max_rank_adapter_diff = global_parity.max_rank_weight_diff;
    let (peak_vram_alloc_bytes, cuda_sync_count) = (
        cluster.sessions[0].allocated_vram_bytes(),
        cluster.sessions.iter().map(|s| s.sync_count()).sum(),
    );
    let is_global_rank_0 = mesh_cfg.nccl_unique_id.is_none() || mesh_cfg.rank == 0;

    let receipt_after = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-cuda-lora-ddp",
        None,
        Some(&cfg.run_id),
    )?;
    if receipt_before.base_sha256 != receipt_after.base_sha256 {
        return Err(CoreError::ArtifactVerify(
            "frozen base model SHA-256 mutated during CUDA multi-GPU LoRA DDP",
        ));
    }
    let target_stats = targets
        .iter()
        .zip(init_weights.iter())
        .map(|(t, (ia, ib))| TargetUpdateStat {
            canonical_key: t.canonical_key.clone(),
            lora_a_delta_l2: l2_diff(ia, &t.lora_a),
            lora_b_delta_l2: l2_diff(ib, &t.lora_b),
        })
        .collect();
    let mut bundle = MultiLoraAdapterBundle {
        schema_version: TV_LORA_V2_SCHEMA.to_string(),
        artifact_id: cfg.artifact_id.clone(),
        run_id: cfg.run_id.clone(),
        magnitude_mode: if prec == CudaTrainPrecision::Nf4 {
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

    // TV-22: Global rank 0 ONLY writes checkpoint & generation-stamped bundle, then broadcasts
    // commit status via NCCL `MIN u32` BEFORE dropping `cluster`!
    let _ = cluster.all_reduce_vote_min_u32(&vec![1_u32; local_n])?;
    let publish_res: CoreResult<()> = if is_global_rank_0 {
        if let Some(sp) = save_ckpt {
            let (mut tensors, mut moments) =
                (Vec::with_capacity(targets.len() * 2), BTreeMap::new());
            for (i, t) in targets.iter().enumerate() {
                let (pa, pb) = (
                    registry.key_to_id[&format!("{}.lora_a", t.canonical_key)],
                    registry.key_to_id[&format!("{}.lora_b", t.canonical_key)],
                );
                tensors.extend([(pa.0, t.lora_a.clone()), (pb.0, t.lora_b.clone())]);
                moments.insert(
                    pa,
                    ParamMomentState {
                        exp_avg: std::mem::take(&mut init_m[i][0]),
                        exp_avg_sq: std::mem::take(&mut init_m[i][1]),
                    },
                );
                moments.insert(
                    pb,
                    ParamMomentState {
                        exp_avg: std::mem::take(&mut init_m[i][2]),
                        exp_avg_sq: std::mem::take(&mut init_m[i][3]),
                    },
                );
            }
            let st = shard_sched.state();
            save_lora_resume_checkpoint_bound_with_epoch(
                sp,
                &receipt_before.base_sha256,
                &ds_sha,
                &cfg.run_id,
                global_step,
                st.epoch,
                st.global_cursor,
                cfg.seed,
                tensors,
                moments,
                global_step,
                &ckpt_binding,
            )?;
        }
        let staging = create_generation_staging_dir(out_dir, global_step)?;
        bundle.save_to_dir(&staging)?;
        commit_generation_staging_dir(&staging, out_dir, global_step)?;
        Ok(())
    } else {
        Ok(())
    };
    let commit_ok =
        cluster.all_reduce_vote_min_u32(&vec![u32::from(publish_res.is_ok()); local_n])?[0];
    drop(rank_states);
    drop(cluster);
    if commit_ok == 0 {
        publish_res?;
        return Err(CoreError::IoError(
            "global rank 0 LoRA DDP publish failed (propagated via NCCL)".to_string(),
        ));
    }

    Ok(MultiGpuLoraDdpReport {
        inner: MultiLayerLoraReport {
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
            attn_workspace_bytes: (cache_slots + 1) * lseb,
            ce_chunk_tokens: ce_chunk,
            peak_vram_alloc_bytes,
            requested_grad_ckpt: scope.grad_checkpoint,
            effective_grad_ckpt: use_grad_ckpt,
            cuda_sync_count,
            host_rss_bytes: crate::rsi_lora_multi::read_current_host_rss_bytes(),
            step_ms: if steps_executed > 0 {
                (train_secs * 1_000.0) / (steps_executed as f64)
            } else {
                0.0
            },
            tok_per_s: if train_secs > 0.0 {
                (tokens_processed as f64) / train_secs
            } else {
                0.0
            },
            precision: prec.as_str().to_string(),
            base_weight_bytes,
            fp32_equiv_base_bytes,
        },
        world_size: world,
        mesh: mesh_cfg.clone(),
        requested_topology,
        actual_topology,
        max_rank_adapter_diff,
        nccl_allreduce_calls,
    })
}
