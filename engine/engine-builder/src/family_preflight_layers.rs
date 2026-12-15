//! Layer-level tensor, attention, FFN, and MoE validation primitives for [`crate::family_preflight`].

use std::collections::BTreeMap;

use crate::family_preflight::{PreflightContext, PreflightTensorInfo};

pub(crate) type TensorMap<'a> = BTreeMap<&'a str, &'a PreflightTensorInfo>;

pub(crate) fn push_missing(
    missing: &mut Vec<String>,
    scope: &str,
    role: &str,
    expected: &str,
    reason: &str,
) {
    missing.push(format!("{scope}: {role} ({expected}: {reason})"));
}

pub(crate) fn check_1d_norm(
    tmap: &TensorMap<'_>,
    names: &[String],
    expected_len: usize,
    scope: &str,
    role: &str,
    missing: &mut Vec<String>,
) -> bool {
    for name in names {
        if let Some(t) = tmap.get(name.as_str()) {
            if t.shape.len() != 1 || (expected_len > 0 && t.shape[0] != expected_len) {
                push_missing(
                    missing,
                    scope,
                    role,
                    name,
                    &format!("expected 1D [{expected_len}], got {:?}", t.shape),
                );
                return false;
            }
            return true;
        }
    }
    let pat = names.first().map_or("norm.weight", String::as_str);
    push_missing(
        missing,
        scope,
        role,
        pat,
        &format!("missing (expected 1D [{expected_len}])"),
    );
    false
}

/// Checks a 2D projection weight and returns `Some((in_dim, out_dim))` on valid shape.
/// GGUF stores `[in_dim, out_dim]`; SafeTensors stores `[out_dim, in_dim]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_2d_proj(
    tmap: &TensorMap<'_>,
    name: &str,
    is_gguf: bool,
    expected_in: Option<usize>,
    expected_out: Option<usize>,
    scope: &str,
    role: &str,
    missing: &mut Vec<String>,
) -> Option<(usize, usize)> {
    let Some(t) = tmap.get(name) else {
        push_missing(missing, scope, role, name, "missing");
        return None;
    };
    if t.shape.len() != 2 || t.shape[0] == 0 || t.shape[1] == 0 {
        push_missing(
            missing,
            scope,
            role,
            name,
            &format!("expected 2D non-zero shape, got {:?}", t.shape),
        );
        return None;
    }
    let (in_dim, out_dim) = if is_gguf {
        (t.shape[0], t.shape[1])
    } else {
        (t.shape[1], t.shape[0])
    };
    if let Some(ei) = expected_in {
        if ei > 0 && in_dim != ei {
            push_missing(
                missing,
                scope,
                role,
                name,
                &format!("expected in_dim={ei}, got shape {:?}", t.shape),
            );
            return None;
        }
    }
    if let Some(eo) = expected_out {
        if eo > 0 && out_dim != eo {
            push_missing(
                missing,
                scope,
                role,
                name,
                &format!("expected out_dim={eo}, got shape {:?}", t.shape),
            );
            return None;
        }
    }
    Some((in_dim, out_dim))
}

/// Validates standard Q/K/V/O (or fused QKV+O) GQA attention weights for a single layer.
pub(crate) fn validate_gqa_attention_layer(
    tmap: &TensorMap<'_>,
    ctx: &PreflightContext<'_>,
    layer: usize,
    st_attn_prefix: &str,
    scope: &str,
    missing: &mut Vec<String>,
) -> bool {
    let h = ctx.hidden_size;
    let (q_name, k_name, v_name, o_name, qkv_name, qn_name, kn_name) = if ctx.is_gguf {
        (
            format!("blk.{layer}.attn_q.weight"),
            format!("blk.{layer}.attn_k.weight"),
            format!("blk.{layer}.attn_v.weight"),
            format!("blk.{layer}.attn_output.weight"),
            format!("blk.{layer}.attn_qkv.weight"),
            format!("blk.{layer}.attn_q_norm.weight"),
            format!("blk.{layer}.attn_k_norm.weight"),
        )
    } else {
        (
            format!("{st_attn_prefix}.q_proj.weight"),
            format!("{st_attn_prefix}.k_proj.weight"),
            format!("{st_attn_prefix}.v_proj.weight"),
            format!("{st_attn_prefix}.o_proj.weight"),
            format!("{st_attn_prefix}.qkv_proj.weight"),
            format!("{st_attn_prefix}.q_norm.weight"),
            format!("{st_attn_prefix}.k_norm.weight"),
        )
    };

    let mut ok = true;
    let use_fused_qkv = tmap.contains_key(qkv_name.as_str())
        && !tmap.contains_key(q_name.as_str())
        && !tmap.contains_key(k_name.as_str())
        && !tmap.contains_key(v_name.as_str());

    if use_fused_qkv {
        let qkv_dims = check_2d_proj(
            tmap,
            &qkv_name,
            ctx.is_gguf,
            Some(h),
            None,
            scope,
            "attention.qkv",
            missing,
        );
        let o_dims = check_2d_proj(
            tmap,
            &o_name,
            ctx.is_gguf,
            None,
            Some(h),
            scope,
            "attention.o",
            missing,
        );
        if let (Some((_, qkv_out)), Some((o_in, _))) = (qkv_dims, o_dims) {
            if qkv_out < o_in {
                push_missing(
                    missing,
                    scope,
                    "attention.qkv",
                    &qkv_name,
                    &format!("fused qkv_out ({qkv_out}) < o_in ({o_in})"),
                );
                ok = false;
            }
        } else {
            ok = false;
        }
    } else {
        let q_dims = check_2d_proj(
            tmap,
            &q_name,
            ctx.is_gguf,
            Some(h),
            None,
            scope,
            "attention.q",
            missing,
        );
        let k_dims = check_2d_proj(
            tmap,
            &k_name,
            ctx.is_gguf,
            Some(h),
            None,
            scope,
            "attention.k",
            missing,
        );
        let v_dims = check_2d_proj(
            tmap,
            &v_name,
            ctx.is_gguf,
            Some(h),
            None,
            scope,
            "attention.v",
            missing,
        );
        let o_dims = check_2d_proj(
            tmap,
            &o_name,
            ctx.is_gguf,
            None,
            Some(h),
            scope,
            "attention.o",
            missing,
        );
        if let (Some((_, q_out)), Some((_, k_out)), Some((_, v_out)), Some((o_in, _))) =
            (q_dims, k_dims, v_dims, o_dims)
        {
            if k_out != v_out {
                push_missing(
                    missing,
                    scope,
                    "attention.kv",
                    &v_name,
                    &format!("k_out ({k_out}) != v_out ({v_out})"),
                );
                ok = false;
            }
            if q_out != o_in && q_out != o_in.saturating_mul(2) {
                push_missing(
                    missing,
                    scope,
                    "attention.qo",
                    &o_name,
                    &format!("o_in ({o_in}) incompatible with q_out ({q_out})"),
                );
                ok = false;
            }
            if ctx.num_q_heads > 0 && ctx.head_dim > 0 {
                let exp_q = ctx.num_q_heads.saturating_mul(ctx.head_dim);
                if q_out != exp_q && q_out != exp_q.saturating_mul(2) {
                    push_missing(
                        missing,
                        scope,
                        "attention.q",
                        &q_name,
                        &format!("expected q_out={exp_q} (or 2x gated), got {q_out}"),
                    );
                    ok = false;
                }
            }
            if ctx.num_kv_heads > 0 && ctx.head_dim > 0 {
                let exp_kv = ctx.num_kv_heads.saturating_mul(ctx.head_dim);
                if k_out != exp_kv {
                    push_missing(
                        missing,
                        scope,
                        "attention.k",
                        &k_name,
                        &format!("expected k_out={exp_kv}, got {k_out}"),
                    );
                    ok = false;
                }
            }
        } else {
            ok = false;
        }
    }

    // Validate optional QK-norm shapes if present.
    for (norm_role, norm_name) in [("attention.q_norm", qn_name), ("attention.k_norm", kn_name)] {
        if let Some(t) = tmap.get(norm_name.as_str()) {
            let valid = t.shape.len() == 1
                && (ctx.head_dim == 0
                    || t.shape[0] == ctx.head_dim
                    || t.shape[0] == ctx.num_q_heads.saturating_mul(ctx.head_dim)
                    || t.shape[0] == ctx.num_kv_heads.saturating_mul(ctx.head_dim));
            if !valid {
                push_missing(
                    missing,
                    scope,
                    norm_role,
                    &norm_name,
                    &format!("unexpected QK-norm shape {:?}", t.shape),
                );
                ok = false;
            }
        }
    }
    ok
}

/// Validates DeepSeek-V2/V3/R1 MLA attention projections for a single layer.
pub(crate) fn validate_mla_attention_layer(
    tmap: &TensorMap<'_>,
    ctx: &PreflightContext<'_>,
    layer: usize,
    scope: &str,
    missing: &mut Vec<String>,
) -> bool {
    let h = ctx.hidden_size;
    let (qa, qb, q_direct, kva, kvb, o_name) = if ctx.is_gguf {
        (
            format!("blk.{layer}.attn_q_a.weight"),
            format!("blk.{layer}.attn_q_b.weight"),
            format!("blk.{layer}.attn_q.weight"),
            format!("blk.{layer}.attn_kv_a_mqa.weight"),
            format!("blk.{layer}.attn_kv_b.weight"),
            format!("blk.{layer}.attn_output.weight"),
        )
    } else {
        let p = format!("model.layers.{layer}.self_attn");
        (
            format!("{p}.q_a_proj.weight"),
            format!("{p}.q_b_proj.weight"),
            format!("{p}.q_proj.weight"),
            format!("{p}.kv_a_proj_with_mqa.weight"),
            format!("{p}.kv_b_proj.weight"),
            format!("{p}.o_proj.weight"),
        )
    };

    let mut ok = true;
    if tmap.contains_key(q_direct.as_str())
        && !tmap.contains_key(qa.as_str())
        && !tmap.contains_key(qb.as_str())
    {
        ok &= check_2d_proj(
            tmap,
            &q_direct,
            ctx.is_gguf,
            Some(h),
            None,
            scope,
            "mla.q",
            missing,
        )
        .is_some();
    } else {
        let qa_d = check_2d_proj(
            tmap,
            &qa,
            ctx.is_gguf,
            Some(h),
            None,
            scope,
            "mla.q_a",
            missing,
        );
        let qb_d = check_2d_proj(
            tmap,
            &qb,
            ctx.is_gguf,
            None,
            None,
            scope,
            "mla.q_b",
            missing,
        );
        if let (Some((_, qa_out)), Some((qb_in, _))) = (qa_d, qb_d) {
            if qa_out != qb_in {
                push_missing(
                    missing,
                    scope,
                    "mla.q_ab",
                    &qb,
                    &format!("q_a_out ({qa_out}) != q_b_in ({qb_in})"),
                );
                ok = false;
            }
        } else {
            ok = false;
        }
    }
    ok &= check_2d_proj(
        tmap,
        &kva,
        ctx.is_gguf,
        Some(h),
        None,
        scope,
        "mla.kv_a",
        missing,
    )
    .is_some();
    ok &= check_2d_proj(
        tmap,
        &kvb,
        ctx.is_gguf,
        None,
        None,
        scope,
        "mla.kv_b",
        missing,
    )
    .is_some();
    ok &= check_2d_proj(
        tmap,
        &o_name,
        ctx.is_gguf,
        None,
        Some(h),
        scope,
        "mla.o",
        missing,
    )
    .is_some();
    ok
}

/// Validates dense SwiGLU/GeGLU FFN projections for a single layer.
pub(crate) fn validate_dense_ffn_layer(
    tmap: &TensorMap<'_>,
    ctx: &PreflightContext<'_>,
    layer: usize,
    scope: &str,
    missing: &mut Vec<String>,
) -> bool {
    let h = ctx.hidden_size;
    let (gate, up, gate_up, down) = if ctx.is_gguf {
        (
            format!("blk.{layer}.ffn_gate.weight"),
            format!("blk.{layer}.ffn_up.weight"),
            format!("blk.{layer}.ffn_gate_up.weight"),
            format!("blk.{layer}.ffn_down.weight"),
        )
    } else {
        let p = format!("model.layers.{layer}.mlp");
        (
            format!("{p}.gate_proj.weight"),
            format!("{p}.up_proj.weight"),
            format!("{p}.gate_up_proj.weight"),
            format!("{p}.down_proj.weight"),
        )
    };

    if tmap.contains_key(gate_up.as_str())
        && !tmap.contains_key(gate.as_str())
        && !tmap.contains_key(up.as_str())
    {
        let gu = check_2d_proj(
            tmap,
            &gate_up,
            ctx.is_gguf,
            Some(h),
            None,
            scope,
            "ffn.gate_up",
            missing,
        );
        let dn = check_2d_proj(
            tmap,
            &down,
            ctx.is_gguf,
            None,
            Some(h),
            scope,
            "ffn.down",
            missing,
        );
        if let (Some((_, gu_out)), Some((dn_in, _))) = (gu, dn) {
            if gu_out != dn_in.saturating_mul(2) {
                push_missing(
                    missing,
                    scope,
                    "ffn.gate_up",
                    &gate_up,
                    &format!("fused gate_up_out ({gu_out}) != 2 * down_in ({dn_in})"),
                );
                return false;
            }
            return true;
        }
        return false;
    }

    let g = check_2d_proj(
        tmap,
        &gate,
        ctx.is_gguf,
        Some(h),
        None,
        scope,
        "ffn.gate",
        missing,
    );
    let u = check_2d_proj(
        tmap,
        &up,
        ctx.is_gguf,
        Some(h),
        None,
        scope,
        "ffn.up",
        missing,
    );
    let d = check_2d_proj(
        tmap,
        &down,
        ctx.is_gguf,
        None,
        Some(h),
        scope,
        "ffn.down",
        missing,
    );
    if let (Some((_, g_out)), Some((_, u_out)), Some((d_in, _))) = (g, u, d) {
        if g_out != u_out || g_out != d_in {
            push_missing(
                missing,
                scope,
                "ffn.dims",
                &down,
                &format!("gate_out ({g_out}), up_out ({u_out}), down_in ({d_in}) mismatch"),
            );
            return false;
        }
        true
    } else {
        false
    }
}

/// Validates a 3D GGML expert slab `[in_dim, out_dim, num_experts]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_gguf_3d_slab(
    tmap: &TensorMap<'_>,
    name: &str,
    expected_in: Option<usize>,
    expected_out: Option<usize>,
    expected_experts: usize,
    scope: &str,
    role: &str,
    missing: &mut Vec<String>,
) -> Option<(usize, usize)> {
    let Some(t) = tmap.get(name) else {
        push_missing(missing, scope, role, name, "missing");
        return None;
    };
    if t.shape.len() != 3 || t.shape[0] == 0 || t.shape[1] == 0 || t.shape[2] == 0 {
        push_missing(
            missing,
            scope,
            role,
            name,
            &format!(
                "expected 3D [in, out, {expected_experts}], got {:?}",
                t.shape
            ),
        );
        return None;
    }
    if t.shape[2] != expected_experts {
        push_missing(
            missing,
            scope,
            role,
            name,
            &format!(
                "expert axis mismatch: expected {expected_experts}, got {:?}",
                t.shape
            ),
        );
        return None;
    }
    if let Some(ei) = expected_in {
        if ei > 0 && t.shape[0] != ei {
            push_missing(
                missing,
                scope,
                role,
                name,
                &format!("expected in_dim={ei}, got {:?}", t.shape),
            );
            return None;
        }
    }
    if let Some(eo) = expected_out {
        if eo > 0 && t.shape[1] != eo {
            push_missing(
                missing,
                scope,
                role,
                name,
                &format!("expected out_dim={eo}, got {:?}", t.shape),
            );
            return None;
        }
    }
    Some((t.shape[0], t.shape[1]))
}

/// Validates GGUF MoE router + 3D routed expert slabs covering all `num_experts`.
pub(crate) fn validate_gguf_moe_layer(
    tmap: &TensorMap<'_>,
    ctx: &PreflightContext<'_>,
    layer: usize,
    ungated_relu2: bool,
    scope: &str,
    missing: &mut Vec<String>,
) -> (bool, usize) {
    let h = ctx.hidden_size;
    let e = ctx.num_experts;
    if e == 0 {
        push_missing(
            missing,
            scope,
            "moe.expert_count",
            "expert_count",
            "expected num_experts > 0",
        );
        return (false, 0);
    }
    let router_name = format!("blk.{layer}.ffn_gate_inp.weight");
    let router_ok = check_2d_proj(
        tmap,
        &router_name,
        true,
        Some(h),
        Some(e),
        scope,
        "moe.router",
        missing,
    )
    .is_some();

    let gate_name = format!("blk.{layer}.ffn_gate_exps.weight");
    let up_name = format!("blk.{layer}.ffn_up_exps.weight");
    let gate_up_name = format!("blk.{layer}.ffn_gate_up_exps.weight");
    let down_name = format!("blk.{layer}.ffn_down_exps.weight");

    let mut exp_count = 0_usize;
    let slabs_ok = if ungated_relu2 {
        let u = check_gguf_3d_slab(
            tmap,
            &up_name,
            Some(h),
            None,
            e,
            scope,
            "moe.up_exps",
            missing,
        );
        let d = check_gguf_3d_slab(
            tmap,
            &down_name,
            None,
            Some(h),
            e,
            scope,
            "moe.down_exps",
            missing,
        );
        exp_count += usize::from(u.is_some()) + usize::from(d.is_some());
        match (u, d) {
            (Some((_, u_out)), Some((d_in, _))) if u_out == d_in => true,
            (Some((_, u_out)), Some((d_in, _))) => {
                push_missing(
                    missing,
                    scope,
                    "moe.dims",
                    &down_name,
                    &format!("up_out ({u_out}) != down_in ({d_in})"),
                );
                false
            }
            _ => false,
        }
    } else if tmap.contains_key(gate_up_name.as_str()) && !tmap.contains_key(gate_name.as_str()) {
        let gu = check_gguf_3d_slab(
            tmap,
            &gate_up_name,
            Some(h),
            None,
            e,
            scope,
            "moe.gate_up_exps",
            missing,
        );
        let d = check_gguf_3d_slab(
            tmap,
            &down_name,
            None,
            Some(h),
            e,
            scope,
            "moe.down_exps",
            missing,
        );
        exp_count += usize::from(gu.is_some()) + usize::from(d.is_some());
        match (gu, d) {
            (Some((_, gu_out)), Some((d_in, _))) if gu_out == d_in.saturating_mul(2) => true,
            (Some((_, gu_out)), Some((d_in, _))) => {
                push_missing(
                    missing,
                    scope,
                    "moe.dims",
                    &gate_up_name,
                    &format!("fused gate_up_out ({gu_out}) != 2 * down_in ({d_in})"),
                );
                false
            }
            _ => false,
        }
    } else {
        let g = check_gguf_3d_slab(
            tmap,
            &gate_name,
            Some(h),
            None,
            e,
            scope,
            "moe.gate_exps",
            missing,
        );
        let u = check_gguf_3d_slab(
            tmap,
            &up_name,
            Some(h),
            None,
            e,
            scope,
            "moe.up_exps",
            missing,
        );
        let d = check_gguf_3d_slab(
            tmap,
            &down_name,
            None,
            Some(h),
            e,
            scope,
            "moe.down_exps",
            missing,
        );
        exp_count += usize::from(g.is_some()) + usize::from(u.is_some()) + usize::from(d.is_some());
        match (g, u, d) {
            (Some((_, g_out)), Some((_, u_out)), Some((d_in, _)))
                if g_out == u_out && g_out == d_in =>
            {
                true
            }
            (Some((_, g_out)), Some((_, u_out)), Some((d_in, _))) => {
                push_missing(
                    missing,
                    scope,
                    "moe.dims",
                    &down_name,
                    &format!("gate_out ({g_out}), up_out ({u_out}), down_in ({d_in}) mismatch"),
                );
                false
            }
            _ => false,
        }
    };
    (router_ok && slabs_ok, exp_count)
}

#[derive(Clone, Copy)]
pub(crate) enum StMoeNaming {
    /// `model.layers.{l}.mlp.gate.weight` + `mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight`
    StandardMlp,
    /// `model.layers.{l}.block_sparse_moe.gate.weight` + `experts.{e}.{w1,w3,w2}.weight` (or StandardMlp)
    Mixtral,
    /// `backbone.layers.{l}.mixer.gate.weight` + optional `fc1/fc2_latent_proj` + `experts.{e}.{up_proj,down_proj}.weight`
    NemotronLatent,
}

/// Validates SafeTensors MoE router + FULL `0..num_experts` expert coverage (per-expert or stacked 3D).
pub(crate) fn validate_st_moe_layer(
    tmap: &TensorMap<'_>,
    ctx: &PreflightContext<'_>,
    layer: usize,
    naming: StMoeNaming,
    scope: &str,
    missing: &mut Vec<String>,
) -> (bool, usize) {
    let h = ctx.hidden_size;
    let e = ctx.num_experts;
    if e == 0 {
        push_missing(
            missing,
            scope,
            "moe.expert_count",
            "num_experts",
            "expected num_experts > 0",
        );
        return (false, 0);
    }

    let (moe_prefix, router_name) = match naming {
        StMoeNaming::StandardMlp => (
            format!("model.layers.{layer}.mlp"),
            format!("model.layers.{layer}.mlp.gate.weight"),
        ),
        StMoeNaming::Mixtral => {
            let bsm_gate = format!("model.layers.{layer}.block_sparse_moe.gate.weight");
            if tmap.contains_key(bsm_gate.as_str()) {
                (format!("model.layers.{layer}.block_sparse_moe"), bsm_gate)
            } else {
                (
                    format!("model.layers.{layer}.mlp"),
                    format!("model.layers.{layer}.mlp.gate.weight"),
                )
            }
        }
        StMoeNaming::NemotronLatent => (
            format!("backbone.layers.{layer}.mixer"),
            format!("backbone.layers.{layer}.mixer.gate.weight"),
        ),
    };

    let router_ok = check_2d_proj(
        tmap,
        &router_name,
        false,
        Some(h),
        Some(e),
        scope,
        "moe.router",
        missing,
    )
    .is_some();

    if matches!(naming, StMoeNaming::NemotronLatent) {
        let fc1_name = format!("{moe_prefix}.fc1_latent_proj.weight");
        let fc2_name = format!("{moe_prefix}.fc2_latent_proj.weight");
        let has_latent = ctx.moe_latent_size.is_some()
            || tmap.contains_key(fc1_name.as_str())
            || tmap.contains_key(fc2_name.as_str());
        let mut expert_in_dim = h;
        let mut latent_ok = true;
        if has_latent {
            let fc1 = check_2d_proj(
                tmap,
                &fc1_name,
                false,
                Some(h),
                ctx.moe_latent_size,
                scope,
                "moe.fc1_latent_proj",
                missing,
            );
            let fc2 = check_2d_proj(
                tmap,
                &fc2_name,
                false,
                ctx.moe_latent_size,
                Some(h),
                scope,
                "moe.fc2_latent_proj",
                missing,
            );
            if let (Some((_, l1)), Some((l2, _))) = (fc1, fc2) {
                if l1 != l2 {
                    push_missing(
                        missing,
                        scope,
                        "moe.latent_dims",
                        &fc2_name,
                        &format!("fc1_out ({l1}) != fc2_in ({l2})"),
                    );
                    latent_ok = false;
                } else {
                    expert_in_dim = l1;
                }
            } else {
                latent_ok = false;
            }
        }

        // Check stacked 3D OR full 0..e per-expert up_proj + down_proj.
        let stacked_up = format!("{moe_prefix}.experts.up_proj.weight");
        let stacked_dn = format!("{moe_prefix}.experts.down_proj.weight");
        if tmap.contains_key(stacked_up.as_str()) || tmap.contains_key(stacked_dn.as_str()) {
            let ok = validate_st_stacked_3d_pair(
                tmap,
                &stacked_up,
                &stacked_dn,
                e,
                expert_in_dim,
                false,
                scope,
                missing,
            );
            let cnt = usize::from(tmap.contains_key(stacked_up.as_str()))
                + usize::from(tmap.contains_key(stacked_dn.as_str()));
            return (router_ok && latent_ok && ok, cnt);
        }

        let mut present = 0_usize;
        let mut missing_experts = Vec::new();
        let mut first_bad: Option<String> = None;
        for eid in 0..e {
            let up = format!("{moe_prefix}.experts.{eid}.up_proj.weight");
            let dn = format!("{moe_prefix}.experts.{eid}.down_proj.weight");
            let has_u = tmap.get(up.as_str());
            let has_d = tmap.get(dn.as_str());
            present += usize::from(has_u.is_some()) + usize::from(has_d.is_some());
            match (has_u, has_d) {
                (Some(ut), Some(dt)) => {
                    let u_ok =
                        ut.shape.len() == 2 && ut.shape[1] == expert_in_dim && ut.shape[0] > 0;
                    let d_ok = dt.shape.len() == 2
                        && dt.shape[0] == expert_in_dim
                        && dt.shape[1] == ut.shape[0];
                    if !(u_ok && d_ok) && first_bad.is_none() {
                        first_bad = Some(format!(
                            "expert {eid} shape mismatch: up={:?} down={:?} (expected in={expert_in_dim})",
                            ut.shape, dt.shape
                        ));
                    }
                }
                _ => missing_experts.push(eid),
            }
        }
        if !missing_experts.is_empty() {
            let first = missing_experts[0];
            push_missing(
                missing,
                scope,
                "moe.experts",
                &format!("{moe_prefix}.experts.{first}.up_proj.weight"),
                &format!(
                    "missing {} of {e} experts (first missing expert={first})",
                    missing_experts.len()
                ),
            );
            return (false, present);
        }
        if let Some(bad) = first_bad {
            push_missing(
                missing,
                scope,
                "moe.experts",
                &format!("{moe_prefix}.experts.{{e}}.{{up,down}}_proj.weight"),
                &bad,
            );
            return (false, present);
        }
        return (router_ok && latent_ok, present);
    }

    // Standard SwiGLU MoE (Qwen4Exp, Qwen3MoE, DeepSeekV3, Mixtral, Inkling2):
    // Check stacked 3D form first (`experts.gate_up_proj` + `experts.down_proj`).
    let stacked_gu = format!("{moe_prefix}.experts.gate_up_proj");
    let stacked_gu_w = format!("{moe_prefix}.experts.gate_up_proj.weight");
    let stacked_dn = format!("{moe_prefix}.experts.down_proj");
    let stacked_dn_w = format!("{moe_prefix}.experts.down_proj.weight");
    if tmap.contains_key(stacked_gu.as_str())
        || tmap.contains_key(stacked_gu_w.as_str())
        || tmap.contains_key(stacked_dn.as_str())
        || tmap.contains_key(stacked_dn_w.as_str())
    {
        let gu_k = if tmap.contains_key(stacked_gu_w.as_str()) {
            stacked_gu_w
        } else {
            stacked_gu
        };
        let dn_k = if tmap.contains_key(stacked_dn_w.as_str()) {
            stacked_dn_w
        } else {
            stacked_dn
        };
        let ok = validate_st_stacked_3d_pair(tmap, &gu_k, &dn_k, e, h, true, scope, missing);
        let cnt = usize::from(tmap.contains_key(gu_k.as_str()))
            + usize::from(tmap.contains_key(dn_k.as_str()));
        return (router_ok && ok, cnt);
    }

    // Per-expert weights: require FULL coverage for EVERY `eid in 0..e`.
    let has_std_gate =
        tmap.contains_key(format!("{moe_prefix}.experts.0.gate_proj.weight").as_str());
    let has_w1 = tmap.contains_key(format!("{moe_prefix}.experts.0.w1.weight").as_str());
    let use_mixtral_w = has_w1 || (matches!(naming, StMoeNaming::Mixtral) && !has_std_gate);
    let (g_suf, u_suf, d_suf) = if use_mixtral_w {
        ("w1.weight", "w3.weight", "w2.weight")
    } else {
        ("gate_proj.weight", "up_proj.weight", "down_proj.weight")
    };

    let mut present = 0_usize;
    let mut missing_experts = Vec::new();
    let mut first_missing_tensor: Option<String> = None;
    let mut first_bad_shape: Option<String> = None;

    for eid in 0..e {
        let ep = format!("{moe_prefix}.experts.{eid}");
        let gu_name = format!("{ep}.gate_up_proj.weight");
        let dn_name = format!("{ep}.{d_suf}");
        if let Some(gut) = tmap.get(gu_name.as_str()) {
            present += 1;
            if let Some(dt) = tmap.get(dn_name.as_str()) {
                present += 1;
                let ok = gut.shape.len() == 2
                    && dt.shape.len() == 2
                    && gut.shape[1] == h
                    && dt.shape[0] == h
                    && gut.shape[0] == dt.shape[1].saturating_mul(2);
                if !ok && first_bad_shape.is_none() {
                    first_bad_shape = Some(format!(
                        "expert {eid} fused gate_up/down shape mismatch: {:?} vs {:?}",
                        gut.shape, dt.shape
                    ));
                }
            } else {
                missing_experts.push(eid);
                if first_missing_tensor.is_none() {
                    first_missing_tensor = Some(dn_name);
                }
            }
            continue;
        }

        let g_name = format!("{ep}.{g_suf}");
        let u_name = format!("{ep}.{u_suf}");
        let gt = tmap.get(g_name.as_str());
        let ut = tmap.get(u_name.as_str());
        let dt = tmap.get(dn_name.as_str());
        present +=
            usize::from(gt.is_some()) + usize::from(ut.is_some()) + usize::from(dt.is_some());
        match (gt, ut, dt) {
            (Some(g), Some(u), Some(d)) => {
                let ok = g.shape.len() == 2
                    && u.shape.len() == 2
                    && d.shape.len() == 2
                    && g.shape[1] == h
                    && u.shape[1] == h
                    && d.shape[0] == h
                    && g.shape[0] == u.shape[0]
                    && g.shape[0] == d.shape[1]
                    && g.shape[0] > 0;
                if !ok && first_bad_shape.is_none() {
                    first_bad_shape = Some(format!(
                        "expert {eid} shape mismatch: gate={:?} up={:?} down={:?} (expected hidden={h})",
                        g.shape, u.shape, d.shape
                    ));
                }
            }
            _ => {
                missing_experts.push(eid);
                if first_missing_tensor.is_none() {
                    first_missing_tensor = Some(if gt.is_none() {
                        g_name
                    } else if ut.is_none() {
                        u_name
                    } else {
                        dn_name
                    });
                }
            }
        }
    }

    if !missing_experts.is_empty() {
        let pat = first_missing_tensor.unwrap_or_else(|| format!("{moe_prefix}.experts.0.{g_suf}"));
        push_missing(
            missing,
            scope,
            "moe.experts",
            &pat,
            &format!(
                "incomplete expert coverage: {} of {e} experts missing required projections",
                missing_experts.len()
            ),
        );
        return (false, present);
    }
    if let Some(bad) = first_bad_shape {
        push_missing(
            missing,
            scope,
            "moe.experts",
            &format!("{moe_prefix}.experts.{{e}}.{{{g_suf},{u_suf},{d_suf}}}"),
            &bad,
        );
        return (false, present);
    }
    (router_ok, present)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_st_stacked_3d_pair(
    tmap: &TensorMap<'_>,
    up_or_gu_name: &str,
    down_name: &str,
    num_experts: usize,
    in_dim: usize,
    fused_gate_up: bool,
    scope: &str,
    missing: &mut Vec<String>,
) -> bool {
    let Some(up_t) = tmap.get(up_or_gu_name) else {
        push_missing(missing, scope, "moe.experts_3d", up_or_gu_name, "missing");
        return false;
    };
    let Some(dn_t) = tmap.get(down_name) else {
        push_missing(missing, scope, "moe.experts_3d", down_name, "missing");
        return false;
    };
    if up_t.shape.len() != 3 || dn_t.shape.len() != 3 {
        push_missing(
            missing,
            scope,
            "moe.experts_3d",
            up_or_gu_name,
            &format!(
                "expected 3D slabs, got {:?} and {:?}",
                up_t.shape, dn_t.shape
            ),
        );
        return false;
    }
    if up_t.shape[0] != num_experts || dn_t.shape[0] != num_experts {
        push_missing(
            missing,
            scope,
            "moe.experts_3d",
            up_or_gu_name,
            &format!(
                "expected axis[0]=={num_experts}, got {:?} and {:?}",
                up_t.shape, dn_t.shape
            ),
        );
        return false;
    }
    // Support both `[E, out, in]` and `[E, in, out]` stacked conventions as long as inner dims match.
    let mult = if fused_gate_up { 2 } else { 1 };
    let std_orient = up_t.shape[2] == in_dim
        && dn_t.shape[1] == in_dim
        && up_t.shape[1] == dn_t.shape[2].saturating_mul(mult);
    let tr_orient = up_t.shape[1] == in_dim
        && dn_t.shape[2] == in_dim
        && up_t.shape[2] == dn_t.shape[1].saturating_mul(mult);
    if !(std_orient || tr_orient) {
        push_missing(
            missing,
            scope,
            "moe.experts_3d",
            down_name,
            &format!(
                "incompatible 3D expert dims {:?} vs {:?} for in_dim={in_dim}",
                up_t.shape, dn_t.shape
            ),
        );
        return false;
    }
    true
}
