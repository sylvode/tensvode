//! Native Multi-Token Prediction (MTP) head loader, compact quantized forward pass,
//! and zero-relaxation exact speculative verification with state rollback for `Qwen4ExpGgufEngine`.

use std::collections::BTreeMap;
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_loader_gguf::ShardedGgufReader;

use crate::qwen4_gguf::{
    QuantizedGgmlMatrix, QuantizedGgmlMoeSlab, Qwen4ExpGgufEngine, Qwen4GenerateReport,
    Qwen4LayerRuntimeState, argmax_logits, dot_f32, matvec_quantized, moe_top_k_matvec,
    read_optional_1d_f32, rms_norm_f32, sigmoid_f32, silu_f32,
};
use crate::qwen4_math::{
    HcModuleWeights, apply_partial_rope, apply_per_head_rmsnorm, build_hc_combine, build_hc_mix,
    select_top_k_softmax_first_masked,
};

/// Structural classification of the `blk.M` MTP layer (`A2.08`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Qwen4MtpKind {
    #[default]
    Absent,
    Dense,
    SharedOnly,
    SparseMoe4Piece,
    SparseAndShared,
}

/// Authoritative verification receipt for real MTP drafting, sparse expert hits,
/// and accept/reject rollback replay parity (`A2.08`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MtpExecutionReceipt {
    pub mtp_loaded: bool,
    pub mtp_kind: Qwen4MtpKind,
    pub drafted_tokens: usize,
    pub expert_hits_by_source_id: BTreeMap<u32, u64>,
    pub accepted_tokens: usize,
    pub rejected_tokens: usize,
    pub rollback_replays: usize,
}

/// Telemetry reported by `Qwen4ExpGgufEngine::generate_greedy_with_mtp`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Qwen4MtpStats {
    pub mtp_loaded: bool,
    pub drafted_tokens: usize,
    pub accepted_tokens: usize,
    pub acceptance_rate: f64,
}

/// Snapshotable recurrent + KV-cache runtime state for exact speculative rollback.
#[derive(Clone)]
pub(crate) struct Qwen4RuntimeState {
    pub(crate) layers: Vec<Qwen4LayerRuntimeState>,
    pub(crate) pos: usize,
}

/// Optional attention weights inside a native `blk.{m}` MTP layer.
#[derive(Clone, Debug)]
struct MtpOptionalAttnWeights {
    attn_norm: Option<Vec<f32>>,
    q_proj: Option<QuantizedGgmlMatrix>,
    k_proj: Option<QuantizedGgmlMatrix>,
    v_proj: Option<QuantizedGgmlMatrix>,
    o_proj: Option<QuantizedGgmlMatrix>,
    gate_proj: Option<QuantizedGgmlMatrix>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    fused_q_gate: bool,
}

/// Optional FFN / MoE / shared-expert weights inside a native `blk.{m}` MTP layer.
#[derive(Clone, Debug)]
struct MtpOptionalFfnWeights {
    ffn_norm: Option<Vec<f32>>,
    gate_proj: Option<QuantizedGgmlMatrix>,
    up_proj: Option<QuantizedGgmlMatrix>,
    down_proj: Option<QuantizedGgmlMatrix>,
    shared_gate: Option<QuantizedGgmlMatrix>,
    shared_up: Option<QuantizedGgmlMatrix>,
    shared_down: Option<QuantizedGgmlMatrix>,
    shared_gate_inp: Option<Vec<f32>>,
    moe_router: Option<QuantizedGgmlMatrix>,
    gate_exps: Option<QuantizedGgmlMoeSlab>,
    up_exps: Option<QuantizedGgmlMoeSlab>,
    down_exps: Option<QuantizedGgmlMoeSlab>,
}

/// Optional mutable `(pos, k_cache, v_cache)` handle for stateful Partial-RoPE GQA.
type MtpKvState<'a> = (usize, &'a mut Vec<Vec<f32>>, &'a mut Vec<Vec<f32>>);

/// Type alias for the native `blk.{m}` (`nextn`) Multi-Token Prediction draft head.
pub type Qwen4MtpHead = Qwen4NativeMtpPredictor;

/// Native `blk.{m}` (`nextn`) Multi-Token Prediction draft head stored in compact
/// quantized GGML wire bytes without expanding 2D/3D matrices into FP32 host memory.
#[derive(Clone, Debug)]
pub struct Qwen4NativeMtpPredictor {
    mtp_layer_idx: usize,
    hidden_dim: usize,
    hc_streams: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
    top_k: usize,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: QuantizedGgmlMatrix,
    hc_attn: Option<HcModuleWeights>,
    hc_ffn: Option<HcModuleWeights>,
    nextn_hc_head: Option<HcModuleWeights>,
    hc_head_norm: Option<Vec<f32>>,
    hc_head_down: Option<QuantizedGgmlMatrix>,
    hc_head_up: Option<QuantizedGgmlMatrix>,
    attn: MtpOptionalAttnWeights,
    ffn: MtpOptionalFfnWeights,
}

impl Qwen4NativeMtpPredictor {
    /// Probes `blk.{mtp_layer_idx}.nextn.eh_proj.weight` in `reader` and, if present,
    /// loads all native MTP projection, normalization, hyper-connection, full-attention,
    /// and MoE/FFN tensors directly in compact quantized wire format.
    pub fn try_from_reader(
        reader: &ShardedGgufReader,
        mtp_layer_idx: usize,
        hidden_dim: usize,
    ) -> CoreResult<Option<Self>> {
        let prefix = format!("blk.{mtp_layer_idx}");
        let eh_name = format!("{prefix}.nextn.eh_proj.weight");
        let Some(eh_proj) = QuantizedGgmlMatrix::try_from_reader(reader, &eh_name)? else {
            return Ok(None);
        };

        let (num_q_heads, num_kv_heads, head_dim, rotary_dim, rope_theta, top_k) =
            match reader.extract_model_hyperparams() {
                Ok(hp) => {
                    let hd = hp.head_dim.max(1);
                    let rdim = hp.rope_dimension_count.unwrap_or(hd / 4).clamp(2, hd) & !1;
                    (
                        hp.head_count.max(1),
                        hp.head_count_kv.max(1),
                        hd,
                        rdim,
                        hp.rope_freq_base,
                        hp.expert_used_count.unwrap_or(2).max(1),
                    )
                }
                Err(_) => (1, 1, hidden_dim.max(1), 2, 10_000_000.0_f32, 2),
            };

        let enorm = read_optional_1d_f32(reader, &format!("{prefix}.nextn.enorm.weight"))?
            .unwrap_or_else(|| vec![1.0_f32; hidden_dim]);
        let hnorm_opt = read_optional_1d_f32(reader, &format!("{prefix}.nextn.hnorm.weight"))?;

        let hc_attn = HcModuleWeights::try_from_reader_layer(reader, &prefix, "hc_attn")?;
        let hc_ffn = HcModuleWeights::try_from_reader_layer(reader, &prefix, "hc_ffn")?;

        let raw_hc_head_norm =
            read_optional_1d_f32(reader, &format!("{prefix}.nextn.hc_head_norm.weight"))?;
        let raw_hc_head_down =
            try_load_optional_2d(reader, &format!("{prefix}.nextn.hc_head_down.weight"))?;
        let raw_hc_head_up =
            try_load_optional_2d(reader, &format!("{prefix}.nextn.hc_head_up.weight"))?;

        let (nextn_hc_head, hc_head_norm, hc_head_down, hc_head_up) =
            match (raw_hc_head_norm, raw_hc_head_down, raw_hc_head_up) {
                (Some(norm), Some(down), Some(up))
                    if norm.len() == down.in_dim
                        && down.out_dim == up.in_dim
                        && up.out_dim == norm.len() =>
                {
                    (
                        Some(HcModuleWeights {
                            norm,
                            down_inject: None,
                            down: Some(down),
                            inject: None,
                            up,
                        }),
                        None,
                        None,
                        None,
                    )
                }
                (norm, down, up) => (None, norm, down, up),
            };

        let hc_streams = infer_hc_streams(
            hidden_dim,
            hnorm_opt.as_deref(),
            nextn_hc_head.as_ref(),
            hc_attn.as_ref(),
            hc_ffn.as_ref(),
        );
        let hnorm = hnorm_opt.unwrap_or_else(|| vec![1.0_f32; hidden_dim * hc_streams]);

        let q_proj = try_load_optional_2d(reader, &format!("{prefix}.attn_q.weight"))?;
        let o_proj = try_load_optional_2d(reader, &format!("{prefix}.attn_output.weight"))?;
        let fused_q_gate = match (&q_proj, &o_proj) {
            (Some(q), Some(o)) => q.out_dim == 2 * o.in_dim,
            (Some(q), None) => q.out_dim == 2 * num_q_heads * head_dim,
            _ => false,
        };

        let attn = MtpOptionalAttnWeights {
            attn_norm: read_optional_1d_f32(reader, &format!("{prefix}.attn_norm.weight"))?,
            q_proj,
            k_proj: try_load_optional_2d(reader, &format!("{prefix}.attn_k.weight"))?,
            v_proj: try_load_optional_2d(reader, &format!("{prefix}.attn_v.weight"))?,
            o_proj,
            gate_proj: try_load_optional_2d(reader, &format!("{prefix}.attn_gate.weight"))?,
            q_norm: read_optional_1d_f32(reader, &format!("{prefix}.attn_q_norm.weight"))?,
            k_norm: read_optional_1d_f32(reader, &format!("{prefix}.attn_k_norm.weight"))?,
            fused_q_gate,
        };

        let ffn_norm = read_optional_1d_f32(reader, &format!("{prefix}.ffn_norm.weight"))?.or(
            read_optional_1d_f32(reader, &format!("{prefix}.post_attention_norm.weight"))?,
        );
        let ffn = MtpOptionalFfnWeights {
            ffn_norm,
            gate_proj: try_load_optional_2d(reader, &format!("{prefix}.ffn_gate.weight"))?,
            up_proj: try_load_optional_2d(reader, &format!("{prefix}.ffn_up.weight"))?,
            down_proj: try_load_optional_2d(reader, &format!("{prefix}.ffn_down.weight"))?,
            shared_gate: try_load_optional_2d(reader, &format!("{prefix}.ffn_gate_shexp.weight"))?,
            shared_up: try_load_optional_2d(reader, &format!("{prefix}.ffn_up_shexp.weight"))?,
            shared_down: try_load_optional_2d(reader, &format!("{prefix}.ffn_down_shexp.weight"))?,
            shared_gate_inp: read_optional_1d_f32(
                reader,
                &format!("{prefix}.ffn_gate_inp_shexp.weight"),
            )?,
            moe_router: try_load_optional_2d(reader, &format!("{prefix}.ffn_gate_inp.weight"))?,
            gate_exps: QuantizedGgmlMoeSlab::try_from_reader(
                reader,
                &format!("{prefix}.ffn_gate_exps.weight"),
            )?,
            up_exps: QuantizedGgmlMoeSlab::try_from_reader(
                reader,
                &format!("{prefix}.ffn_up_exps.weight"),
            )?,
            down_exps: QuantizedGgmlMoeSlab::try_from_reader(
                reader,
                &format!("{prefix}.ffn_down_exps.weight"),
            )?,
        };

        Ok(Some(Self {
            mtp_layer_idx,
            hidden_dim,
            hc_streams,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            rope_theta,
            top_k,
            enorm,
            hnorm,
            eh_proj,
            hc_attn,
            hc_ffn,
            nextn_hc_head,
            hc_head_norm,
            hc_head_down,
            hc_head_up,
            attn,
            ffn,
        }))
    }

    /// Strict MTP loader (`A2.08`): when metadata declares `nextn_predict_layers > 0`,
    /// requires `blk.M.nextn.eh_proj.weight` AND rejects incomplete 4-piece sparse MoE,
    /// incomplete shared expert, or incomplete dense MTP layers (never silently disables MTP!).
    pub fn try_from_reader_strict(
        reader: &ShardedGgufReader,
        mtp_layer_idx: usize,
        hidden_dim: usize,
        expected_expert_count: usize,
        expected_top_k: usize,
    ) -> CoreResult<Self> {
        let mut mtp = Self::try_from_reader(reader, mtp_layer_idx, hidden_dim)?.ok_or(
            CoreError::ArtifactCorrupted(
                "declared nextn MTP layer missing blk.M.nextn.eh_proj.weight",
            ),
        )?;
        mtp.top_k = expected_top_k.max(1);

        let sparse_present = [
            mtp.ffn.moe_router.is_some(),
            mtp.ffn.gate_exps.is_some(),
            mtp.ffn.up_exps.is_some(),
            mtp.ffn.down_exps.is_some(),
        ];
        let sparse_count = sparse_present.iter().filter(|&&b| b).count();
        if sparse_count > 0 && sparse_count < 4 {
            return Err(CoreError::ArtifactCorrupted(
                "incomplete 4-piece sparse MTP layer (requires ffn_gate_inp, ffn_gate_exps, ffn_up_exps, ffn_down_exps)",
            ));
        }
        if sparse_count == 4 {
            let r = mtp
                .ffn
                .moe_router
                .as_ref()
                .ok_or(CoreError::ArtifactCorrupted("missing mtp router"))?;
            let g = mtp
                .ffn
                .gate_exps
                .as_ref()
                .ok_or(CoreError::ArtifactCorrupted("missing mtp gate_exps"))?;
            let u = mtp
                .ffn
                .up_exps
                .as_ref()
                .ok_or(CoreError::ArtifactCorrupted("missing mtp up_exps"))?;
            let d = mtp
                .ffn
                .down_exps
                .as_ref()
                .ok_or(CoreError::ArtifactCorrupted("missing mtp down_exps"))?;
            if r.in_dim != hidden_dim
                || r.out_dim != expected_expert_count
                || g.num_experts != expected_expert_count
                || u.num_experts != expected_expert_count
                || d.num_experts != expected_expert_count
                || g.in_dim != hidden_dim
                || u.in_dim != hidden_dim
                || g.out_dim != u.out_dim
                || d.in_dim != g.out_dim
                || d.out_dim != hidden_dim
            {
                return Err(CoreError::InvalidLayout(
                    "strict 4-piece sparse MTP tensor dimension mismatch",
                ));
            }
        }

        let shared_present = [
            mtp.ffn.shared_gate.is_some(),
            mtp.ffn.shared_up.is_some(),
            mtp.ffn.shared_down.is_some(),
            mtp.ffn.shared_gate_inp.is_some(),
        ];
        let shared_count = shared_present.iter().filter(|&&b| b).count();
        if shared_count > 0 && shared_count < 4 {
            return Err(CoreError::ArtifactCorrupted(
                "incomplete shared expert in MTP layer",
            ));
        }
        if shared_count == 4 {
            let sgi = mtp
                .ffn
                .shared_gate_inp
                .as_ref()
                .ok_or(CoreError::ArtifactCorrupted("missing mtp shared_gate_inp"))?;
            if sgi.len() != hidden_dim {
                return Err(CoreError::InvalidLayout(
                    "strict MTP ffn_gate_inp_shexp length mismatch with hidden_dim",
                ));
            }
        }

        let dense_count = [
            mtp.ffn.gate_proj.is_some(),
            mtp.ffn.up_proj.is_some(),
            mtp.ffn.down_proj.is_some(),
        ]
        .iter()
        .filter(|&&b| b)
        .count();
        if dense_count > 0 && dense_count < 3 {
            return Err(CoreError::ArtifactCorrupted(
                "incomplete dense FFN in MTP layer",
            ));
        }
        Ok(mtp)
    }

    /// Classifies the loaded MTP FFN/MoE structure (`A2.08`).
    #[must_use]
    pub fn mtp_kind(&self) -> Qwen4MtpKind {
        let has_sparse = self.ffn.moe_router.is_some()
            && self.ffn.gate_exps.is_some()
            && self.ffn.up_exps.is_some()
            && self.ffn.down_exps.is_some();
        let has_shared = self.ffn.shared_gate.is_some()
            && self.ffn.shared_up.is_some()
            && self.ffn.shared_down.is_some();
        let has_dense = self.ffn.gate_proj.is_some()
            && self.ffn.up_proj.is_some()
            && self.ffn.down_proj.is_some();
        match (has_sparse, has_shared, has_dense) {
            (true, true, _) => Qwen4MtpKind::SparseAndShared,
            (true, false, _) => Qwen4MtpKind::SparseMoe4Piece,
            (false, true, false) => Qwen4MtpKind::SharedOnly,
            (false, _, true) => Qwen4MtpKind::Dense,
            (false, false, false) => Qwen4MtpKind::Dense,
        }
    }

    /// Runs the MTP body with optional pre-selection logical expert mask and returns
    /// `(head_input, h_nextn, routed_expert_hits)` so callers can project through either untied
    /// `output.weight` or tied `token_embd.weight` and audit exact sparse MTP expert hits (`A2.08`).
    #[allow(clippy::type_complexity)]
    pub fn forward_hidden_with_expert_trace(
        &self,
        token_embed: &[f32],
        target_hidden_prev: &[f32],
        rms_eps: f32,
        allowed_source_ids: Option<&[usize]>,
    ) -> CoreResult<(Vec<f32>, Vec<f32>, Vec<(u32, f32)>)> {
        let mut hits = Vec::new();
        if self.hc_streams > 1 {
            let n_embd = self.hidden_dim;
            let hc = self.hc_streams;
            let hc_dim = hc * n_embd;
            let h_in = align_vector_dim(target_hidden_prev, hc_dim);
            let h_norm_flat = if self.hnorm.len() == hc_dim {
                rms_norm_f32(&h_in, &self.hnorm, rms_eps)
            } else {
                rms_norm_f32(&h_in, &vec![1.0_f32; hc_dim], rms_eps)
            };
            let e_norm = rms_norm_f32(token_embed, &self.enorm, rms_eps);
            let mut res_hc = Vec::with_capacity(hc);
            let mut eh_in = vec![0.0_f32; 2 * n_embd];
            eh_in[..n_embd].copy_from_slice(&e_norm);
            for s in 0..hc {
                eh_in[n_embd..].copy_from_slice(&h_norm_flat[s * n_embd..(s + 1) * n_embd]);
                res_hc.push(matvec_quantized(&self.eh_proj, &eh_in)?);
            }
            if let Some(hc_ffn) = &self.hc_ffn {
                let (x_ffn, ffn_inject) = build_hc_mix(&res_hc, hc_ffn, rms_eps)?;
                if let Some(y_ffn) =
                    self.run_ffn_or_moe_traced(&x_ffn, allowed_source_ids, &mut hits)?
                {
                    if let Some(inj) = &ffn_inject {
                        build_hc_combine(&mut res_hc, &y_ffn, inj);
                    } else {
                        add_to_all_streams(&mut res_hc, &y_ffn);
                    }
                }
            } else {
                let mean = stream_mean(&res_hc);
                let x_ffn = optional_rms_norm(&mean, self.ffn.ffn_norm.as_deref(), rms_eps);
                if let Some(y_ffn) =
                    self.run_ffn_or_moe_traced(&x_ffn, allowed_source_ids, &mut hits)?
                {
                    add_to_all_streams(&mut res_hc, &y_ffn);
                }
            }
            let mut h_nextn = Vec::with_capacity(hc_dim);
            for stream in &res_hc {
                h_nextn.extend_from_slice(stream);
            }
            let cur = if let Some(head_hc) = &self.nextn_hc_head {
                build_hc_mix(&res_hc, head_hc, rms_eps)?.0
            } else {
                let mean = stream_mean(&res_hc);
                optional_rms_norm(&mean, self.hc_head_norm.as_deref(), rms_eps)
            };
            return Ok((cur, h_nextn, hits));
        }

        let e_norm = rms_norm_f32(token_embed, &self.enorm, rms_eps);
        let mut h = if self.eh_proj.in_dim == e_norm.len() {
            let h_norm = self.prepare_h_norm_legacy(target_hidden_prev, e_norm.len(), rms_eps)?;
            let fused: Vec<f32> = e_norm
                .iter()
                .zip(h_norm.iter())
                .map(|(&e, &hv)| e + hv)
                .collect();
            matvec_quantized(&self.eh_proj, &fused)?
        } else {
            let h_target_len =
                self.eh_proj
                    .in_dim
                    .checked_sub(e_norm.len())
                    .ok_or(CoreError::InvalidLayout(
                        "MTP eh_proj input dimension smaller than token embedding",
                    ))?;
            let h_norm = self.prepare_h_norm_legacy(target_hidden_prev, h_target_len, rms_eps)?;
            let mut concat = Vec::with_capacity(self.eh_proj.in_dim);
            concat.extend_from_slice(&e_norm);
            concat.extend_from_slice(&h_norm);
            matvec_quantized(&self.eh_proj, &concat)?
        };
        let x_attn = optional_rms_norm(&h, self.attn.attn_norm.as_deref(), rms_eps);
        if let Some(y_attn) = self.run_full_attn(&x_attn, None, rms_eps)? {
            for (dst, &delta) in h.iter_mut().zip(y_attn.iter()) {
                *dst += delta;
            }
        }
        let x_ffn = optional_rms_norm(&h, self.ffn.ffn_norm.as_deref(), rms_eps);
        if let Some(y_ffn) = self.run_ffn_or_moe_traced(&x_ffn, allowed_source_ids, &mut hits)? {
            for (dst, &delta) in h.iter_mut().zip(y_ffn.iter()) {
                *dst += delta;
            }
        }
        let h_nextn = h.clone();
        Ok((h, h_nextn, hits))
    }

    /// Returns the GGUF block index (e.g. `40` for `blk.40`) from which this MTP head was loaded.
    #[must_use]
    pub fn mtp_layer_idx(&self) -> usize {
        self.mtp_layer_idx
    }

    /// Returns the number of Hyper-Connection residual streams (`4` for real `qwen4exp`, `1` for
    /// single-stream synthetic fallback).
    #[must_use]
    pub fn hc_streams(&self) -> usize {
        self.hc_streams
    }

    /// Returns `true` when full `qwen4exp` Hyper-Connection modules (`hc_attn`, `hc_ffn`,
    /// `nextn.hc_head_*`) are loaded.
    #[must_use]
    pub fn has_full_hc_modules(&self) -> bool {
        self.nextn_hc_head.is_some() && self.hc_attn.is_some() && self.hc_ffn.is_some()
    }

    /// Returns the total resident byte size of all loaded MTP tensors.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        let f32_opt = |v: Option<&[f32]>| v.map_or(0, |w| w.len().saturating_mul(4));
        let mat_opt = |m: Option<&QuantizedGgmlMatrix>| m.map_or(0, |w| w.raw_bytes.len());
        let slab_opt = |s: Option<&QuantizedGgmlMoeSlab>| s.map_or(0, |w| w.raw_bytes.len());
        let hc_opt = |h: Option<&HcModuleWeights>| h.map_or(0, HcModuleWeights::resident_bytes);

        self.enorm
            .len()
            .saturating_mul(4)
            .saturating_add(self.hnorm.len().saturating_mul(4))
            .saturating_add(self.eh_proj.raw_bytes.len())
            .saturating_add(hc_opt(self.hc_attn.as_ref()))
            .saturating_add(hc_opt(self.hc_ffn.as_ref()))
            .saturating_add(hc_opt(self.nextn_hc_head.as_ref()))
            .saturating_add(f32_opt(self.hc_head_norm.as_deref()))
            .saturating_add(mat_opt(self.hc_head_down.as_ref()))
            .saturating_add(mat_opt(self.hc_head_up.as_ref()))
            .saturating_add(f32_opt(self.attn.attn_norm.as_deref()))
            .saturating_add(mat_opt(self.attn.q_proj.as_ref()))
            .saturating_add(mat_opt(self.attn.k_proj.as_ref()))
            .saturating_add(mat_opt(self.attn.v_proj.as_ref()))
            .saturating_add(mat_opt(self.attn.o_proj.as_ref()))
            .saturating_add(mat_opt(self.attn.gate_proj.as_ref()))
            .saturating_add(f32_opt(self.attn.q_norm.as_deref()))
            .saturating_add(f32_opt(self.attn.k_norm.as_deref()))
            .saturating_add(f32_opt(self.ffn.ffn_norm.as_deref()))
            .saturating_add(mat_opt(self.ffn.gate_proj.as_ref()))
            .saturating_add(mat_opt(self.ffn.up_proj.as_ref()))
            .saturating_add(mat_opt(self.ffn.down_proj.as_ref()))
            .saturating_add(mat_opt(self.ffn.shared_gate.as_ref()))
            .saturating_add(mat_opt(self.ffn.shared_up.as_ref()))
            .saturating_add(mat_opt(self.ffn.shared_down.as_ref()))
            .saturating_add(f32_opt(self.ffn.shared_gate_inp.as_deref()))
            .saturating_add(mat_opt(self.ffn.moe_router.as_ref()))
            .saturating_add(slab_opt(self.ffn.gate_exps.as_ref()))
            .saturating_add(slab_opt(self.ffn.up_exps.as_ref()))
            .saturating_add(slab_opt(self.ffn.down_exps.as_ref()))
    }

    /// Predicts the next greedy draft token ID from the current token embedding and
    /// previous target hidden state, projecting through the shared target `output.weight`.
    pub fn predict_next_draft_token(
        &self,
        token_embed: &[f32],
        target_hidden_prev: &[f32],
        output_head: &QuantizedGgmlMatrix,
        rms_eps: f32,
    ) -> CoreResult<u32> {
        let (logits, _) =
            self.forward_logits_and_hidden(token_embed, target_hidden_prev, output_head, rms_eps)?;
        Ok(argmax_logits(&logits).0)
    }

    /// Runs the stateless single-step `blk.{m}` (`nextn`) forward pass and returns
    /// `(logits, h_nextn)`, where `h_nextn` is the post-FFN multi-stream residual suitable
    /// for chained multi-step drafting.
    pub fn forward_logits_and_hidden(
        &self,
        token_embed: &[f32],
        target_hidden_prev: &[f32],
        output_head: &QuantizedGgmlMatrix,
        rms_eps: f32,
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        self.forward_inner(token_embed, target_hidden_prev, output_head, None, rms_eps)
    }

    /// Runs the stateful `blk.{m}` (`nextn`) forward pass with explicit Partial-RoPE GQA KV cache
    /// (`k_cache`, `v_cache`) at sequence position `pos`, returning `(logits, h_nextn)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_logits_and_hidden_with_kv(
        &self,
        token_embed: &[f32],
        target_hidden_prev: &[f32],
        output_head: &QuantizedGgmlMatrix,
        pos: usize,
        k_cache: &mut Vec<Vec<f32>>,
        v_cache: &mut Vec<Vec<f32>>,
        rms_eps: f32,
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        self.forward_inner(
            token_embed,
            target_hidden_prev,
            output_head,
            Some((pos, k_cache, v_cache)),
            rms_eps,
        )
    }

    fn forward_inner(
        &self,
        token_embed: &[f32],
        target_hidden_prev: &[f32],
        output_head: &QuantizedGgmlMatrix,
        kv_state: Option<MtpKvState<'_>>,
        rms_eps: f32,
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        if token_embed.is_empty() || target_hidden_prev.is_empty() {
            return Err(CoreError::InvalidLayout(
                "MTP predict_next_draft_token inputs must be non-empty",
            ));
        }

        if self.hc_streams > 1 {
            return self.forward_multistream_hc(
                token_embed,
                target_hidden_prev,
                output_head,
                kv_state,
                rms_eps,
            );
        }

        self.forward_single_stream_legacy(
            token_embed,
            target_hidden_prev,
            output_head,
            kv_state,
            rms_eps,
        )
    }

    /// Exact `qwen4exp` multi-stream `blk.40` (`nextn`) forward pass:
    /// 1. Single RMSNorm `hnorm` over the entire `hc * n_embd` trunk residual.
    /// 2. Token embedding RMSNorm `enorm` over `n_embd`.
    /// 3. Per-stream `[e_norm ; h_norm[s]] -> eh_proj` producing `res_hc` (`hc` streams).
    /// 4. `hc_attn` mix -> FullAttn -> `build_hc_combine`.
    /// 5. `hc_ffn` mix -> Sparse MoE + Shared Expert -> `build_hc_combine`.
    /// 6. Flatten `res_hc` to `h_nextn`, mix via `nextn.hc_head_{norm,down,up}`, project via `output.weight`.
    fn forward_multistream_hc(
        &self,
        token_embed: &[f32],
        target_hidden_prev: &[f32],
        output_head: &QuantizedGgmlMatrix,
        kv_state: Option<MtpKvState<'_>>,
        rms_eps: f32,
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        let n_embd = self.hidden_dim;
        let hc = self.hc_streams;
        let hc_dim = hc * n_embd;

        if token_embed.len() != n_embd || self.enorm.len() != n_embd {
            return Err(CoreError::InvalidLayout(
                "MTP multi-stream token_embed or enorm length mismatch with hidden_dim",
            ));
        }
        if self.eh_proj.in_dim != 2 * n_embd || self.eh_proj.out_dim != n_embd {
            return Err(CoreError::InvalidLayout(
                "MTP multi-stream eh_proj dimensions must be [2*n_embd, n_embd]",
            ));
        }

        let h_in = if target_hidden_prev.len() == hc_dim {
            target_hidden_prev.to_vec()
        } else {
            align_vector_dim(target_hidden_prev, hc_dim)
        };

        // Single RMSNorm over the whole hc * n_embd trunk residual (not per stream).
        let h_norm_flat = if self.hnorm.len() == hc_dim {
            rms_norm_f32(&h_in, &self.hnorm, rms_eps)
        } else {
            let ones = vec![1.0_f32; hc_dim];
            rms_norm_f32(&h_in, &ones, rms_eps)
        };

        // Token embedding RMSNorm, broadcast across all hc streams.
        let e_norm = rms_norm_f32(token_embed, &self.enorm, rms_eps);

        // Per-stream [e_norm ; h_norm[s]] -> eh_proj -> res_hc[s].
        let mut res_hc = Vec::with_capacity(hc);
        let mut eh_in = vec![0.0_f32; 2 * n_embd];
        eh_in[..n_embd].copy_from_slice(&e_norm);
        for s in 0..hc {
            eh_in[n_embd..].copy_from_slice(&h_norm_flat[s * n_embd..(s + 1) * n_embd]);
            res_hc.push(matvec_quantized(&self.eh_proj, &eh_in)?);
        }

        // Attention sub-block: hc_attn mix -> FullAttn -> hc_combine.
        if let Some(hc_attn) = &self.hc_attn {
            let (x_attn, attn_inject) = build_hc_mix(&res_hc, hc_attn, rms_eps)?;
            if let Some(y_attn) = self.run_full_attn(&x_attn, kv_state, rms_eps)? {
                if let Some(inj) = &attn_inject {
                    build_hc_combine(&mut res_hc, &y_attn, inj);
                } else {
                    add_to_all_streams(&mut res_hc, &y_attn);
                }
            }
        } else if self.attn.v_proj.is_some() && self.attn.o_proj.is_some() {
            let mean = stream_mean(&res_hc);
            let x_attn = optional_rms_norm(&mean, self.attn.attn_norm.as_deref(), rms_eps);
            if let Some(y_attn) = self.run_full_attn(&x_attn, kv_state, rms_eps)? {
                add_to_all_streams(&mut res_hc, &y_attn);
            }
        }

        // FFN / MoE sub-block: hc_ffn mix -> MoE + Shared Expert -> hc_combine.
        if let Some(hc_ffn) = &self.hc_ffn {
            let (x_ffn, ffn_inject) = build_hc_mix(&res_hc, hc_ffn, rms_eps)?;
            if let Some(y_ffn) = self.run_ffn_or_moe(&x_ffn)? {
                if let Some(inj) = &ffn_inject {
                    build_hc_combine(&mut res_hc, &y_ffn, inj);
                } else {
                    add_to_all_streams(&mut res_hc, &y_ffn);
                }
            }
        } else {
            let mean = stream_mean(&res_hc);
            let x_ffn = optional_rms_norm(&mean, self.ffn.ffn_norm.as_deref(), rms_eps);
            if let Some(y_ffn) = self.run_ffn_or_moe(&x_ffn)? {
                add_to_all_streams(&mut res_hc, &y_ffn);
            }
        }

        // Flatten residual streams for next draft step (res->t_h_nextn).
        let mut h_nextn = Vec::with_capacity(hc_dim);
        for stream in &res_hc {
            h_nextn.extend_from_slice(stream);
        }

        // Collapse streams via nextn.hc_head_{norm,down,up} (or fallback mean + norm).
        let cur = if let Some(head_hc) = &self.nextn_hc_head {
            build_hc_mix(&res_hc, head_hc, rms_eps)?.0
        } else {
            let mean = stream_mean(&res_hc);
            optional_rms_norm(&mean, self.hc_head_norm.as_deref(), rms_eps)
        };

        let head_in = align_vector_dim(&cur, output_head.in_dim);
        let logits = matvec_quantized(output_head, &head_in)?;
        Ok((logits, h_nextn))
    }

    /// Single-stream synthetic `blk.{N}` fallback preserving full backwards compatibility.
    fn forward_single_stream_legacy(
        &self,
        token_embed: &[f32],
        target_hidden_prev: &[f32],
        output_head: &QuantizedGgmlMatrix,
        kv_state: Option<MtpKvState<'_>>,
        rms_eps: f32,
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        let e_norm = rms_norm_f32(token_embed, &self.enorm, rms_eps);
        let mut h = if self.eh_proj.in_dim == e_norm.len() {
            let h_norm = self.prepare_h_norm_legacy(target_hidden_prev, e_norm.len(), rms_eps)?;
            let fused: Vec<f32> = e_norm
                .iter()
                .zip(h_norm.iter())
                .map(|(&e, &hv)| e + hv)
                .collect();
            matvec_quantized(&self.eh_proj, &fused)?
        } else {
            let h_target_len =
                self.eh_proj
                    .in_dim
                    .checked_sub(e_norm.len())
                    .ok_or(CoreError::InvalidLayout(
                        "MTP eh_proj input dimension smaller than token embedding",
                    ))?;
            let h_norm = self.prepare_h_norm_legacy(target_hidden_prev, h_target_len, rms_eps)?;

            let mut concat = Vec::with_capacity(self.eh_proj.in_dim);
            concat.extend_from_slice(&e_norm);
            concat.extend_from_slice(&h_norm);
            if concat.len() != self.eh_proj.in_dim {
                return Err(CoreError::InvalidLayout(
                    "MTP concatenated [e_norm, h_norm] length mismatch with eh_proj",
                ));
            }

            matvec_quantized(&self.eh_proj, &concat)?
        };
        let x_attn = optional_rms_norm(&h, self.attn.attn_norm.as_deref(), rms_eps);
        if let Some(y_attn) = self.run_full_attn(&x_attn, kv_state, rms_eps)? {
            for (dst, &delta) in h.iter_mut().zip(y_attn.iter()) {
                *dst += delta;
            }
        }

        let x_ffn = optional_rms_norm(&h, self.ffn.ffn_norm.as_deref(), rms_eps);
        if let Some(y_ffn) = self.run_ffn_or_moe(&x_ffn)? {
            for (dst, &delta) in h.iter_mut().zip(y_ffn.iter()) {
                *dst += delta;
            }
        }

        let h_nextn = h.clone();

        if let Some(hc_norm) = &self.hc_head_norm {
            if hc_norm.len() == h.len() {
                h = rms_norm_f32(&h, hc_norm, rms_eps);
            }
        }
        if let (Some(down), Some(up)) = (&self.hc_head_down, &self.hc_head_up) {
            if down.in_dim == h.len()
                && up.in_dim == down.out_dim
                && up.out_dim == output_head.in_dim
            {
                let mid = matvec_quantized(down, &h)?;
                h = matvec_quantized(up, &mid)?;
            }
        }

        let head_in = align_vector_dim(&h, output_head.in_dim);
        let logits = matvec_quantized(output_head, &head_in)?;
        Ok((logits, h_nextn))
    }

    fn prepare_h_norm_legacy(
        &self,
        target_hidden_prev: &[f32],
        target_len: usize,
        rms_eps: f32,
    ) -> CoreResult<Vec<f32>> {
        let normed = if target_hidden_prev.len() == self.hnorm.len() {
            rms_norm_f32(target_hidden_prev, &self.hnorm, rms_eps)
        } else if target_hidden_prev.len() > self.hnorm.len() && !self.hnorm.is_empty() {
            let folded = fold_or_truncate(target_hidden_prev, self.hnorm.len());
            rms_norm_f32(&folded, &self.hnorm, rms_eps)
        } else if self.hnorm.len() > target_hidden_prev.len() {
            if target_len == target_hidden_prev.len() {
                rms_norm_f32(
                    target_hidden_prev,
                    &self.hnorm[..target_hidden_prev.len()],
                    rms_eps,
                )
            } else {
                let expanded = align_vector_dim(target_hidden_prev, self.hnorm.len());
                rms_norm_f32(&expanded, &self.hnorm, rms_eps)
            }
        } else {
            let fallback = vec![1.0_f32; self.hidden_dim.max(1)];
            rms_norm_f32(target_hidden_prev, &fallback, rms_eps)
        };

        if normed.len() == target_len {
            return Ok(normed);
        }
        if let Some(down) = &self.hc_head_down {
            if down.in_dim == normed.len() && down.out_dim == target_len {
                return matvec_quantized(down, &normed);
            }
        }
        if let Some(up) = &self.hc_head_up {
            if up.in_dim == normed.len() && up.out_dim == target_len {
                return matvec_quantized(up, &normed);
            }
        }
        Ok(align_vector_dim(&normed, target_len))
    }

    fn run_full_attn(
        &self,
        x: &[f32],
        kv_state: Option<MtpKvState<'_>>,
        rms_eps: f32,
    ) -> CoreResult<Option<Vec<f32>>> {
        let (Some(v_proj), Some(o_proj)) = (&self.attn.v_proj, &self.attn.o_proj) else {
            return Ok(None);
        };
        if v_proj.in_dim != x.len() || o_proj.out_dim != x.len() {
            return Ok(None);
        }

        let q_total = o_proj.in_dim;
        let num_q_heads = self.num_q_heads.max(1);
        let head_dim = if self.head_dim > 0 && num_q_heads * self.head_dim == q_total {
            self.head_dim
        } else if q_total % num_q_heads == 0 {
            q_total / num_q_heads
        } else {
            q_total
        };
        let num_kv_heads =
            if self.num_kv_heads > 0 && self.num_kv_heads * head_dim == v_proj.out_dim {
                self.num_kv_heads
            } else if head_dim > 0 && v_proj.out_dim % head_dim == 0 {
                (v_proj.out_dim / head_dim).max(1)
            } else {
                1
            };
        let group_size = (num_q_heads / num_kv_heads).max(1);

        let v = matvec_quantized(v_proj, x)?;

        let need_q = kv_state.is_some() || self.attn.fused_q_gate;
        let (mut q_opt, fused_gate) = if need_q {
            if let Some(q_proj) = &self.attn.q_proj {
                if q_proj.in_dim == x.len() {
                    let q_raw = matvec_quantized(q_proj, x)?;
                    if self.attn.fused_q_gate && q_raw.len() == 2 * q_total {
                        let mut q_part = vec![0.0_f32; q_total];
                        let mut g_part = vec![0.0_f32; q_total];
                        for h in 0..num_q_heads {
                            let src = h * 2 * head_dim;
                            let dst = h * head_dim;
                            q_part[dst..dst + head_dim]
                                .copy_from_slice(&q_raw[src..src + head_dim]);
                            g_part[dst..dst + head_dim]
                                .copy_from_slice(&q_raw[src + head_dim..src + 2 * head_dim]);
                        }
                        (Some(q_part), Some(g_part))
                    } else if q_raw.len() == q_total {
                        (Some(q_raw), None)
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let mut ctx = if let (Some((pos, k_cache, v_cache)), Some(k_proj), Some(mut q)) =
            (kv_state, &self.attn.k_proj, q_opt.take())
        {
            let mut k = matvec_quantized(k_proj, x)?;
            if let Some(qn) = &self.attn.q_norm {
                if qn.len() == head_dim {
                    apply_per_head_rmsnorm(&mut q, num_q_heads, head_dim, qn, rms_eps);
                }
            }
            if let Some(kn) = &self.attn.k_norm {
                if kn.len() == head_dim {
                    apply_per_head_rmsnorm(&mut k, num_kv_heads, head_dim, kn, rms_eps);
                }
            }
            let rotary_dim = self.rotary_dim.clamp(2, head_dim) & !1;
            let q_rot =
                apply_partial_rope(&q, pos, num_q_heads, head_dim, rotary_dim, self.rope_theta)?;
            let k_rot =
                apply_partial_rope(&k, pos, num_kv_heads, head_dim, rotary_dim, self.rope_theta)?;
            k_cache.push(k_rot);
            v_cache.push(v);

            let seq_len = k_cache.len();
            let scale = 1.0_f32 / (head_dim as f32).sqrt();
            let mut out_ctx = vec![0.0_f32; q_total];
            for qh in 0..num_q_heads {
                let kvh = (qh / group_size).min(num_kv_heads.saturating_sub(1));
                let q_head = &q_rot[qh * head_dim..(qh + 1) * head_dim];
                let mut scores = Vec::with_capacity(seq_len);
                let mut max_score = f32::NEG_INFINITY;
                for k_step in k_cache.iter() {
                    let k_head = &k_step[kvh * head_dim..(kvh + 1) * head_dim];
                    let s = dot_f32(q_head, k_head) * scale;
                    if s > max_score {
                        max_score = s;
                    }
                    scores.push(s);
                }
                let mut denom = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_score).exp();
                    denom += *s;
                }
                let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                let dst = &mut out_ctx[qh * head_dim..(qh + 1) * head_dim];
                for (t, &prob_unnorm) in scores.iter().enumerate() {
                    let prob = prob_unnorm * inv_denom;
                    let v_head = &v_cache[t][kvh * head_dim..(kvh + 1) * head_dim];
                    for (o, &vv) in dst.iter_mut().zip(v_head.iter()) {
                        *o = prob.mul_add(vv, *o);
                    }
                }
            }
            out_ctx
        } else {
            // Single-position causal self-attention: softmax weight is identically 1.0,
            // so each query head qh copies KV head kvh = qh / group_size.
            let mut out_ctx = vec![0.0_f32; q_total];
            for qh in 0..num_q_heads {
                let kvh = (qh / group_size).min(num_kv_heads.saturating_sub(1));
                let src_start = kvh * head_dim;
                let dst_start = qh * head_dim;
                if src_start + head_dim <= v.len() && dst_start + head_dim <= out_ctx.len() {
                    out_ctx[dst_start..dst_start + head_dim]
                        .copy_from_slice(&v[src_start..src_start + head_dim]);
                }
            }
            out_ctx
        };

        let gate = match fused_gate {
            Some(g) => Some(g),
            None => match &self.attn.gate_proj {
                Some(gp) if gp.in_dim == x.len() && gp.out_dim == ctx.len() => {
                    Some(matvec_quantized(gp, x)?)
                }
                _ => None,
            },
        };
        if let Some(g_vec) = gate {
            for (c, &gv) in ctx.iter_mut().zip(g_vec.iter()) {
                *c *= sigmoid_f32(gv);
            }
        }

        let y = matvec_quantized(o_proj, &ctx)?;
        Ok(Some(y))
    }

    fn run_ffn_or_moe(&self, x: &[f32]) -> CoreResult<Option<Vec<f32>>> {
        let mut ignored = Vec::new();
        self.run_ffn_or_moe_traced(x, None, &mut ignored)
    }

    fn run_ffn_or_moe_traced(
        &self,
        x: &[f32],
        allowed_source_ids: Option<&[usize]>,
        expert_hits: &mut Vec<(u32, f32)>,
    ) -> CoreResult<Option<Vec<f32>>> {
        let mut out = vec![0.0_f32; x.len()];
        let mut ran = false;

        // 1) Sparse Top-K MoE (softmax-before-TopK, matching qwen4exp)
        if let (Some(router), Some(gate_exps), Some(up_exps), Some(down_exps)) = (
            &self.ffn.moe_router,
            &self.ffn.gate_exps,
            &self.ffn.up_exps,
            &self.ffn.down_exps,
        ) {
            if router.in_dim == x.len()
                && gate_exps.in_dim == x.len()
                && up_exps.in_dim == x.len()
                && down_exps.out_dim == x.len()
            {
                let router_logits = matvec_quantized(router, x)?;
                let (expert_ids, expert_weights) = select_top_k_softmax_first_masked(
                    &router_logits,
                    self.top_k,
                    allowed_source_ids,
                );
                for (&eid, &weight) in expert_ids.iter().zip(expert_weights.iter()) {
                    expert_hits.push((eid, weight));
                    let gate = moe_top_k_matvec(gate_exps, x, &[eid], &[1.0])?;
                    let up = moe_top_k_matvec(up_exps, x, &[eid], &[1.0])?;
                    let act: Vec<f32> = gate
                        .iter()
                        .zip(up.iter())
                        .map(|(&g, &u)| silu_f32(g) * u)
                        .collect();
                    let down = moe_top_k_matvec(down_exps, &act, &[eid], &[weight])?;
                    for (dst, &d) in out.iter_mut().zip(down.iter()) {
                        *dst += d;
                    }
                }
                ran = true;
            }
        }

        // 2) Dense FFN fallback when sparse MoE slabs are absent
        if !ran {
            if let (Some(g_w), Some(u_w), Some(d_w)) =
                (&self.ffn.gate_proj, &self.ffn.up_proj, &self.ffn.down_proj)
            {
                if g_w.in_dim == x.len()
                    && u_w.in_dim == x.len()
                    && g_w.out_dim == u_w.out_dim
                    && d_w.in_dim == g_w.out_dim
                    && d_w.out_dim == x.len()
                {
                    let g = matvec_quantized(g_w, x)?;
                    let u = matvec_quantized(u_w, x)?;
                    let act: Vec<f32> = g
                        .iter()
                        .zip(u.iter())
                        .map(|(&gv, &uv)| silu_f32(gv) * uv)
                        .collect();
                    let y = matvec_quantized(d_w, &act)?;
                    for (dst, &delta) in out.iter_mut().zip(y.iter()) {
                        *dst += delta;
                    }
                    ran = true;
                }
            }
        }

        // 3) Shared Expert (added alongside Sparse MoE in qwen4exp)
        if let (Some(sg), Some(su), Some(sd)) = (
            &self.ffn.shared_gate,
            &self.ffn.shared_up,
            &self.ffn.shared_down,
        ) {
            if sg.in_dim == x.len()
                && su.in_dim == x.len()
                && sg.out_dim == su.out_dim
                && sd.in_dim == sg.out_dim
                && sd.out_dim == x.len()
            {
                let g = matvec_quantized(sg, x)?;
                let u = matvec_quantized(su, x)?;
                let act: Vec<f32> = g
                    .iter()
                    .zip(u.iter())
                    .map(|(&gv, &uv)| silu_f32(gv) * uv)
                    .collect();
                let y = matvec_quantized(sd, &act)?;
                let scale = match &self.ffn.shared_gate_inp {
                    Some(w) if w.len() == x.len() => sigmoid_f32(dot_f32(w, x)),
                    _ => 1.0_f32,
                };
                for (dst, &delta) in out.iter_mut().zip(y.iter()) {
                    *dst = scale.mul_add(delta, *dst);
                }
                ran = true;
            }
        }

        if ran { Ok(Some(out)) } else { Ok(None) }
    }
}

fn infer_hc_streams(
    hidden_dim: usize,
    hnorm: Option<&[f32]>,
    nextn_hc_head: Option<&HcModuleWeights>,
    hc_attn: Option<&HcModuleWeights>,
    hc_ffn: Option<&HcModuleWeights>,
) -> usize {
    if hidden_dim == 0 {
        return 1;
    }
    if let Some(h) = hnorm {
        if h.len() > hidden_dim && h.len() % hidden_dim == 0 {
            return h.len() / hidden_dim;
        }
    }
    for hc_mod in [nextn_hc_head, hc_attn, hc_ffn].into_iter().flatten() {
        if hc_mod.norm.len() > hidden_dim && hc_mod.norm.len() % hidden_dim == 0 {
            return hc_mod.norm.len() / hidden_dim;
        }
    }
    1
}

fn optional_rms_norm(x: &[f32], weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    match weight {
        Some(w) if w.len() == x.len() => rms_norm_f32(x, w, eps),
        _ => x.to_vec(),
    }
}

fn stream_mean(streams: &[Vec<f32>]) -> Vec<f32> {
    if streams.is_empty() {
        return Vec::new();
    }
    let n = streams[0].len();
    let inv = 1.0_f32 / (streams.len() as f32);
    let mut out = vec![0.0_f32; n];
    for s in streams {
        for (dst, &v) in out.iter_mut().zip(s.iter()) {
            *dst = inv.mul_add(v, *dst);
        }
    }
    out
}

fn add_to_all_streams(streams: &mut [Vec<f32>], delta: &[f32]) {
    for stream in streams.iter_mut() {
        for (dst, &d) in stream.iter_mut().zip(delta.iter()) {
            *dst += d;
        }
    }
}

fn try_load_optional_2d(
    reader: &ShardedGgufReader,
    name: &str,
) -> CoreResult<Option<QuantizedGgmlMatrix>> {
    let Some(loc) = reader.tensor_info(name) else {
        return Ok(None);
    };
    if loc.dims.len() != 2 {
        return Ok(None);
    }
    QuantizedGgmlMatrix::try_from_reader(reader, name)
}

fn fold_or_truncate(src: &[f32], target_len: usize) -> Vec<f32> {
    if target_len == 0 {
        return Vec::new();
    }
    if src.len() >= target_len && src.len() % target_len == 0 {
        let streams = src.len() / target_len;
        let inv = 1.0_f32 / (streams as f32);
        let mut out = vec![0.0_f32; target_len];
        for s in 0..streams {
            let chunk = &src[s * target_len..(s + 1) * target_len];
            for (dst, &val) in out.iter_mut().zip(chunk.iter()) {
                *dst = inv.mul_add(val, *dst);
            }
        }
        out
    } else {
        src.iter().copied().take(target_len).collect()
    }
}

fn align_vector_dim(src: &[f32], target_len: usize) -> Vec<f32> {
    if src.len() == target_len {
        return src.to_vec();
    }
    if src.len() > target_len {
        return fold_or_truncate(src, target_len);
    }
    let mut out = vec![0.0_f32; target_len];
    if src.is_empty() {
        return out;
    }
    for (idx, slot) in out.iter_mut().enumerate() {
        *slot = src[idx % src.len()];
    }
    out
}

enum MtpStepOutcome {
    Eos {
        accepted_draft: bool,
    },
    AcceptedSingle {
        token: TokenId,
        hidden: Vec<f32>,
    },
    AcceptedThenEos {
        token: TokenId,
    },
    AcceptedWithBonus {
        draft: TokenId,
        bonus: TokenId,
        hidden: Vec<f32>,
    },
    Rejected {
        target: TokenId,
        hidden: Vec<f32>,
    },
}

fn verify_draft_and_step(
    engine: &Qwen4ExpGgufEngine,
    runtime_state: &mut Qwen4RuntimeState,
    cur_tok: TokenId,
    draft_tok: TokenId,
    eos: TokenId,
    remaining_budget: usize,
) -> CoreResult<MtpStepOutcome> {
    // Snapshot runtime state BEFORE verifying [cur_tok, draft_tok].
    let pre_verify_snapshot = runtime_state.clone();

    let (logits_1, hidden_1) = match engine.forward_token_with_hidden(
        cur_tok,
        runtime_state.pos,
        &mut runtime_state.layers,
    ) {
        Ok(res) => {
            runtime_state.pos += 1;
            res
        }
        Err(err) => {
            *runtime_state = pre_verify_snapshot;
            return Err(err);
        }
    };
    let target_1 = argmax_logits(&logits_1);

    if target_1 == eos {
        return Ok(MtpStepOutcome::Eos {
            accepted_draft: target_1 == draft_tok,
        });
    }

    if target_1 == draft_tok {
        if remaining_budget <= 1 {
            return Ok(MtpStepOutcome::AcceptedSingle {
                token: draft_tok,
                hidden: hidden_1,
            });
        }

        // Exact zero-relaxation match: immediately run draft_tok to obtain the bonus token.
        let state_after_first = runtime_state.clone();
        let (logits_bonus, hidden_bonus) = match engine.forward_token_with_hidden(
            draft_tok,
            runtime_state.pos,
            &mut runtime_state.layers,
        ) {
            Ok(res) => {
                runtime_state.pos += 1;
                res
            }
            Err(err) => {
                *runtime_state = state_after_first;
                return Err(err);
            }
        };
        let bonus_tok = argmax_logits(&logits_bonus);
        if bonus_tok == eos {
            return Ok(MtpStepOutcome::AcceptedThenEos { token: draft_tok });
        }
        return Ok(MtpStepOutcome::AcceptedWithBonus {
            draft: draft_tok,
            bonus: bonus_tok,
            hidden: hidden_bonus,
        });
    }

    // Draft rejected cleanly with zero speculative state pollution.
    Ok(MtpStepOutcome::Rejected {
        target: target_1,
        hidden: hidden_1,
    })
}

/// Runs greedy generation with optional zero-relaxation native MTP speculative drafting,
/// exact target verification, and clean runtime-state rollback on draft rejection.
pub(crate) fn run_generate_greedy_with_mtp(
    engine: &Qwen4ExpGgufEngine,
    prompt: &str,
    max_new_tokens: usize,
    enable_mtp: bool,
) -> CoreResult<(Qwen4GenerateReport, Qwen4MtpStats)> {
    let max_tokens = max_new_tokens.max(1);
    let mut prompt_ids = engine.encode_prompt_tokens(prompt)?;
    if prompt_ids.is_empty() {
        prompt_ids.push(engine.bos_or_zero_token());
    }

    let mut runtime_state = Qwen4RuntimeState {
        layers: engine.init_layer_states_pub(),
        pos: 0,
    };

    let t_start = Instant::now();
    let mut last_logits = Vec::new();
    let mut last_hidden = Vec::new();

    for &tok in &prompt_ids {
        let (logits, hidden) =
            engine.forward_token_with_hidden(tok, runtime_state.pos, &mut runtime_state.layers)?;
        runtime_state.pos += 1;
        last_logits = logits;
        last_hidden = hidden;
    }

    let eos = engine.eos_token();
    let mut generated_tokens = Vec::with_capacity(max_tokens);
    let mut finish_reason = "Length";

    let mut stats = Qwen4MtpStats {
        mtp_loaded: engine.mtp_predictor().is_some(),
        drafted_tokens: 0,
        accepted_tokens: 0,
        acceptance_rate: 0.0,
    };

    let first_tok = argmax_logits(&last_logits);
    let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    if first_tok == eos {
        finish_reason = "Eos";
    } else {
        generated_tokens.push(first_tok);
        let mut cur_tok = first_tok;
        let mut cur_hidden = last_hidden;

        let active_mtp = if enable_mtp {
            engine
                .mtp_predictor()
                .and_then(|mtp| engine.output_head_ref().map(|head| (mtp, head)))
        } else {
            None
        };

        while generated_tokens.len() < max_tokens {
            if let Some((mtp, output_head)) = active_mtp {
                let tok_emb = engine.lookup_token_embedding(cur_tok)?;
                let draft_id = mtp.predict_next_draft_token(
                    &tok_emb,
                    &cur_hidden,
                    output_head,
                    engine.rms_eps(),
                )?;
                let draft_tok = TokenId(draft_id);
                stats.drafted_tokens += 1;

                let remaining = max_tokens - generated_tokens.len();
                match verify_draft_and_step(
                    engine,
                    &mut runtime_state,
                    cur_tok,
                    draft_tok,
                    eos,
                    remaining,
                )? {
                    MtpStepOutcome::Eos { accepted_draft } => {
                        if accepted_draft {
                            stats.accepted_tokens += 1;
                        }
                        finish_reason = "Eos";
                        break;
                    }
                    MtpStepOutcome::AcceptedSingle { token, hidden } => {
                        stats.accepted_tokens += 1;
                        generated_tokens.push(token);
                        cur_tok = token;
                        cur_hidden = hidden;
                    }
                    MtpStepOutcome::AcceptedThenEos { token } => {
                        stats.accepted_tokens += 1;
                        generated_tokens.push(token);
                        finish_reason = "Eos";
                        break;
                    }
                    MtpStepOutcome::AcceptedWithBonus {
                        draft,
                        bonus,
                        hidden,
                    } => {
                        stats.accepted_tokens += 1;
                        generated_tokens.push(draft);
                        generated_tokens.push(bonus);
                        cur_tok = bonus;
                        cur_hidden = hidden;
                    }
                    MtpStepOutcome::Rejected { target, hidden } => {
                        generated_tokens.push(target);
                        cur_tok = target;
                        cur_hidden = hidden;
                    }
                }
            } else {
                let (logits, hidden) = engine.forward_token_with_hidden(
                    cur_tok,
                    runtime_state.pos,
                    &mut runtime_state.layers,
                )?;
                runtime_state.pos += 1;
                let next_tok = argmax_logits(&logits);
                if next_tok == eos {
                    finish_reason = "Eos";
                    break;
                }
                generated_tokens.push(next_tok);
                cur_tok = next_tok;
                cur_hidden = hidden;
            }
        }
    }

    if stats.drafted_tokens > 0 {
        stats.acceptance_rate = (stats.accepted_tokens as f64) / (stats.drafted_tokens as f64);
    }

    let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let decode_ms = (total_ms - ttft_ms).max(0.0);
    let decode_tokens = generated_tokens.len().saturating_sub(1);
    let decode_tok_s = if decode_tokens > 0 && decode_ms > 0.0 {
        (decode_tokens as f64) / (decode_ms / 1000.0)
    } else if !generated_tokens.is_empty() && total_ms > 0.0 {
        (generated_tokens.len() as f64) / (total_ms / 1000.0)
    } else {
        0.0
    };
    let itl_ms = if decode_tokens > 0 {
        decode_ms / (decode_tokens as f64)
    } else {
        0.0
    };

    let text = engine.decode_tokens_lossy(&generated_tokens)?;
    let report = Qwen4GenerateReport {
        prompt_tokens: prompt_ids.len(),
        restored_prefix: 0,
        generated_token_count: generated_tokens.len(),
        generated_tokens,
        text,
        finish_reason,
        load_ms: engine.load_ms(),
        ttft_ms,
        itl_ms,
        decode_tok_s,
        total_ms,
    };

    Ok((report, stats))
}

#[cfg(test)]
#[path = "qwen4_mtp_tests.rs"]
mod tests;
