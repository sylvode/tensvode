//! Heterogeneous MoE bucketing, gated/2-projection execution, route-weight placement,
//! and re-exports of channel selection and DeepSeek-V4.1 dual-bias `sqrtsoftplus` routing
//! (`Q15`, `Q16`, `Q68`, `DS.3`).

pub use crate::moe_route::{
    ChannelSelectOutput, DS41_ROUTE_EPS, DS41_ROUTE_SCALE, DS41_SWIGLU_LIMIT, DsRouteOutput,
    channel_select, ds_route, ds_route_from_logits,
};

use crate::linear::{
    ActQuantMode, Epilogue, activation_quantize, linear_gemm, linear_gemm_quant_act,
};
use crate::weights::QuantWeightMatrix;
use std::collections::BTreeMap;
use tensvode_core_dtype::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
use tensvode_quant_core::{CancelToken, CoreError, CoreResult, DType, QuantErrorCode};

/// Site where the routing weight `w_i` is applied relative to `down` input cast/quantization (`DS.3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RouteWeightSite {
    /// Multiply `w_i * h` BEFORE casting to input activation dtype and `act_quant` entering `down`.
    BeforeDownCast,
    /// Multiply `w_i * y_i` AFTER `down` projection during reduction.
    AfterDown,
}

/// Optional activation clamping specification inside `moe.gate_up.v1` (`DS.3`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActClampSpec {
    None,
    /// DS V4.1 asymmetric clamp: `g = min(g, limit)` (NO lower clamp!), `u = clamp(u, -limit, limit)`.
    AsymmetricUpperGate {
        limit: f32,
    },
}

/// MoE FFN activation topology distinguishing 3-projection gated vs 2-projection Nemotron-H (`Q15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MoeActivation {
    /// 3-projection (`gate`, `up`, `down`) with `SiLU(gate) * up`.
    SiLuGated,
    /// 2-projection (`up`, `down`, `gate = None`) with `ReLU(up)^2` (Nemotron-H, F08).
    ReLu2TwoProj,
}

/// Single routed token-to-expert assignment in logical route order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TokenRoute {
    pub token_idx: usize,
    pub expert_orig_id: u32,
    pub weight: f32,
}

/// Quantized projection weights of one MoE expert (`gate` absent on 2-projection experts).
#[derive(Clone, Debug)]
pub struct ExpertWeights {
    pub origin_id: u32,
    pub gate: Option<QuantWeightMatrix>,
    pub up: QuantWeightMatrix,
    pub down: QuantWeightMatrix,
}

impl ExpertWeights {
    /// Canonical format signature string across `(gate?, up, down)` for homogeneous bucketing.
    #[must_use]
    pub fn format_signature(&self) -> String {
        let g_fmt = self
            .gate
            .as_ref()
            .map_or("none", QuantWeightMatrix::format_id);
        format!("{g_fmt}|{}|{}", self.up.format_id(), self.down.format_id())
    }

    /// Validates projection presence (`SiLuGated` vs `ReLu2TwoProj`) and `[I, H]` / `[H, I]` shapes.
    pub fn validate(&self, activation: MoeActivation) -> CoreResult<(usize, usize)> {
        self.up.validate()?;
        self.down.validate()?;
        let inter = self.up.rows();
        let hidden = self.up.cols();
        if self.down.rows() != hidden || self.down.cols() != inter {
            return Err(CoreError::quant(
                QuantErrorCode::ProjectionDesync,
                "ExpertWeights::validate",
                format!(
                    "expert {} down shape [{}, {}] incompatible with up [{inter}, {hidden}]",
                    self.origin_id,
                    self.down.rows(),
                    self.down.cols()
                ),
            ));
        }
        match activation {
            MoeActivation::SiLuGated => {
                let gate = self.gate.as_ref().ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ProjectionDesync,
                        "ExpertWeights::validate",
                        format!(
                            "SiLuGated expert {} missing gate projection",
                            self.origin_id
                        ),
                    )
                })?;
                gate.validate()?;
                if gate.rows() != inter || gate.cols() != hidden {
                    return Err(CoreError::quant(
                        QuantErrorCode::ProjectionDesync,
                        "ExpertWeights::validate",
                        format!(
                            "expert {} gate shape [{}, {}] != up [{inter}, {hidden}]",
                            self.origin_id,
                            gate.rows(),
                            gate.cols()
                        ),
                    ));
                }
            }
            MoeActivation::ReLu2TwoProj => {
                if self.gate.is_some() {
                    return Err(CoreError::quant(
                        QuantErrorCode::ProjectionDesync,
                        "ExpertWeights::validate",
                        format!(
                            "ReLu2TwoProj expert {} forbids third gate projection",
                            self.origin_id
                        ),
                    ));
                }
            }
        }
        Ok((inter, hidden))
    }
}

/// One routed entry packed into a homogeneous [`MoeBucket`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeBucketEntry {
    pub route_idx: usize,
    pub token_idx: usize,
    pub weight: f32,
}

/// Homogeneous expert bucket grouping tokens routed to the same expert and format signature.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeBucket {
    pub expert_orig_id: u32,
    pub format_signature: String,
    pub entries: Vec<MoeBucketEntry>,
}

/// Output of `moe.bucket.v1` including exact `inverse_perm` back to logical route order.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeBucketPlan {
    pub num_tokens: usize,
    pub num_routes: usize,
    pub buckets: Vec<MoeBucket>,
    /// Bijection mapping flat bucketed index -> original `route_idx` in `0..num_routes`.
    pub inverse_perm: Vec<usize>,
}

/// Groups token routes into homogeneous expert buckets (`moe.bucket.v1`, `Q15`).
pub fn moe_bucket(
    num_tokens: usize,
    routes: &[TokenRoute],
    experts: &BTreeMap<u32, ExpertWeights>,
    cancel: &CancelToken,
) -> CoreResult<MoeBucketPlan> {
    cancel.check("moe.bucket.v1")?;
    if num_tokens == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "moe.bucket.v1",
            "num_tokens must be >= 1",
        ));
    }
    let mut grouped: BTreeMap<(u32, String), Vec<MoeBucketEntry>> = BTreeMap::new();
    for (route_idx, route) in routes.iter().enumerate() {
        if route.token_idx >= num_tokens {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "moe.bucket.v1",
                format!(
                    "route[{route_idx}].token_idx {} >= num_tokens {num_tokens}",
                    route.token_idx
                ),
            ));
        }
        if !route.weight.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "moe.bucket.v1",
                format!("non-finite route weight at route[{route_idx}]"),
            ));
        }
        let expert = experts.get(&route.expert_orig_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ProjectionDesync,
                "moe.bucket.v1",
                format!(
                    "expert origin_id {} missing from layer bindings",
                    route.expert_orig_id
                ),
            )
        })?;
        let key = (route.expert_orig_id, expert.format_signature());
        grouped.entry(key).or_default().push(MoeBucketEntry {
            route_idx,
            token_idx: route.token_idx,
            weight: route.weight,
        });
    }

    let mut buckets = Vec::with_capacity(grouped.len());
    let mut inverse_perm = Vec::with_capacity(routes.len());
    for ((expert_orig_id, format_signature), entries) in grouped {
        for entry in &entries {
            inverse_perm.push(entry.route_idx);
        }
        buckets.push(MoeBucket {
            expert_orig_id,
            format_signature,
            entries,
        });
    }
    Ok(MoeBucketPlan {
        num_tokens,
        num_routes: routes.len(),
        buckets,
        inverse_perm,
    })
}

fn linear_maybe_act_quant(
    x: &[f32],
    m: usize,
    w: &QuantWeightMatrix,
    act_quant: Option<ActQuantMode>,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    match act_quant {
        None => linear_gemm(x, m, w, cancel),
        Some(mode) => {
            let aq = activation_quantize(x, m, w.cols(), mode, cancel)?;
            linear_gemm_quant_act(&aq, w, cancel)
        }
    }
}

fn validate_clamp(clamp: ActClampSpec) -> CoreResult<Option<f32>> {
    match clamp {
        ActClampSpec::None => Ok(None),
        ActClampSpec::AsymmetricUpperGate { limit } => {
            if !limit.is_finite() || limit <= 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "moe.gate_up.v1",
                    format!("ActClampSpec limit must be positive finite, got {limit}"),
                ));
            }
            Ok(Some(limit))
        }
    }
}

/// Executes `moe.gate_up.v1` supporting both 3-projection `SiLuGated` and 2-projection
/// `ReLu2TwoProj` experts plus DS V4.1 asymmetric upper-only gate clamping (`Q15`, `Q68`).
pub fn moe_gate_up(
    x_bucket: &[f32],
    m: usize,
    expert: &ExpertWeights,
    activation: MoeActivation,
    clamp: ActClampSpec,
    act_quant: Option<ActQuantMode>,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    cancel.check("moe.gate_up.v1")?;
    let (inter, hidden) = expert.validate(activation)?;
    let limit_opt = validate_clamp(clamp)?;
    if m == 0 || x_bucket.len() != m * hidden {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "moe.gate_up.v1",
            format!(
                "expected x_bucket shape [{m}, {hidden}], got len {}",
                x_bucket.len()
            ),
        ));
    }
    match activation {
        MoeActivation::SiLuGated => {
            let gate_w = expert.gate.as_ref().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ProjectionDesync,
                    "moe.gate_up.v1",
                    "SiLuGated requires gate projection",
                )
            })?;
            let g_vec = linear_maybe_act_quant(x_bucket, m, gate_w, act_quant, cancel)?;
            let u_vec = linear_maybe_act_quant(x_bucket, m, &expert.up, act_quant, cancel)?;
            let mut h = Vec::with_capacity(m * inter);
            for (&g_raw, &u_raw) in g_vec.iter().zip(u_vec.iter()) {
                let (g, u) = if let Some(lim) = limit_opt {
                    (g_raw.min(lim), u_raw.clamp(-lim, lim))
                } else {
                    (g_raw, u_raw)
                };
                h.push(Epilogue::SiLu.apply(g) * u);
            }
            Ok(h)
        }
        MoeActivation::ReLu2TwoProj => {
            let u_vec = linear_maybe_act_quant(x_bucket, m, &expert.up, act_quant, cancel)?;
            let mut h = Vec::with_capacity(m * inter);
            for &u_raw in &u_vec {
                let u = if let Some(lim) = limit_opt {
                    u_raw.clamp(-lim, lim)
                } else {
                    u_raw
                };
                h.push(Epilogue::ReLu2.apply(u));
            }
            Ok(h)
        }
    }
}

/// Output of `moe.down.v1` carrying explicit provenance of whether route weight was already applied.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeDownOutput {
    pub y_bucket: Vec<f32>,
    pub weight_applied: bool,
}

fn cast_scalar_dtype(v: f32, dtype: DType) -> CoreResult<f32> {
    if !v.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "moe.down.v1",
            "non-finite hidden activation entering down projection",
        ));
    }
    match dtype {
        DType::FP32 => Ok(v),
        DType::BF16 => Ok(bf16_to_f32(f32_to_bf16(v))),
        DType::FP16 => {
            let out = f16_to_f32(f32_to_f16(v));
            if !out.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "moe.down.v1",
                    "activation overflowed FP16 cast before down projection",
                ));
            }
            Ok(out)
        }
        other => Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "moe.down.v1",
            format!("unsupported MoE activation input_dtype {other:?}"),
        )),
    }
}

/// Executes `moe.down.v1` respecting [`RouteWeightSite::BeforeDownCast`] vs [`RouteWeightSite::AfterDown`].
#[allow(clippy::too_many_arguments)]
pub fn moe_down(
    h_bucket: &[f32],
    m: usize,
    route_weights: &[f32],
    weight_site: RouteWeightSite,
    input_dtype: DType,
    down_act_quant: Option<ActQuantMode>,
    down: &QuantWeightMatrix,
    cancel: &CancelToken,
) -> CoreResult<MoeDownOutput> {
    cancel.check("moe.down.v1")?;
    down.validate()?;
    let inter = down.cols();
    if m == 0 || h_bucket.len() != m * inter || route_weights.len() != m {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "moe.down.v1",
            format!(
                "shape mismatch: h_bucket len={}, expected {}*{inter}, weights len={}",
                h_bucket.len(),
                m,
                route_weights.len()
            ),
        ));
    }
    let mut prepared = Vec::with_capacity(m * inter);
    let weight_applied = matches!(weight_site, RouteWeightSite::BeforeDownCast);
    for tok in 0..m {
        let w_i = route_weights[tok];
        if !w_i.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "moe.down.v1",
                "non-finite route weight in moe_down",
            ));
        }
        let h_row = &h_bucket[tok * inter..(tok + 1) * inter];
        for &val in h_row {
            let scaled = if weight_applied { w_i * val } else { val };
            prepared.push(cast_scalar_dtype(scaled, input_dtype)?);
        }
    }
    let y_bucket = linear_maybe_act_quant(&prepared, m, down, down_act_quant, cancel)?;
    Ok(MoeDownOutput {
        y_bucket,
        weight_applied,
    })
}

/// Reduces bucketed expert outputs back to `[num_tokens, hidden]` in exact logical route order
/// and adds optional unweighted `shared_output` strictly ONCE (`moe.reduce.v1`, `Q15`).
pub fn moe_reduce(
    num_tokens: usize,
    hidden: usize,
    plan: &MoeBucketPlan,
    bucket_outputs: &[MoeDownOutput],
    shared_output: Option<&[f32]>,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    cancel.check("moe.reduce.v1")?;
    if num_tokens == 0 || hidden == 0 || num_tokens != plan.num_tokens {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "moe.reduce.v1",
            "num_tokens / hidden mismatch against MoeBucketPlan",
        ));
    }
    if bucket_outputs.len() != plan.buckets.len() || plan.inverse_perm.len() != plan.num_routes {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "moe.reduce.v1",
            "bucket_outputs or inverse_perm length mismatch",
        ));
    }
    let mut seen_routes = vec![false; plan.num_routes];
    for &r_idx in &plan.inverse_perm {
        if r_idx >= plan.num_routes || seen_routes[r_idx] {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "moe.reduce.v1",
                format!("corrupted inverse_perm entry {r_idx}"),
            ));
        }
        seen_routes[r_idx] = true;
    }

    let mut route_loc: Vec<Option<(usize, usize, MoeBucketEntry)>> = vec![None; plan.num_routes];
    let mut flat_pos = 0_usize;
    for (b_idx, (bucket, b_out)) in plan.buckets.iter().zip(bucket_outputs.iter()).enumerate() {
        if b_out.y_bucket.len() != bucket.entries.len() * hidden {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "moe.reduce.v1",
                format!("bucket {b_idx} output length mismatch"),
            ));
        }
        for (l_idx, &entry) in bucket.entries.iter().enumerate() {
            if flat_pos >= plan.inverse_perm.len() || plan.inverse_perm[flat_pos] != entry.route_idx
            {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "moe.reduce.v1",
                    "inverse_perm out of sync with bucket entries",
                ));
            }
            route_loc[entry.route_idx] = Some((b_idx, l_idx, entry));
            flat_pos += 1;
        }
    }

    let mut acc = vec![0.0_f64; num_tokens * hidden];
    for loc in route_loc {
        let Some((b_idx, l_idx, entry)) = loc else {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "moe.reduce.v1",
                "missing route slot during reduction",
            ));
        };
        let b_out = &bucket_outputs[b_idx];
        let y_row = &b_out.y_bucket[l_idx * hidden..(l_idx + 1) * hidden];
        let mult = if b_out.weight_applied {
            1.0_f64
        } else {
            f64::from(entry.weight)
        };
        let dst = &mut acc[entry.token_idx * hidden..(entry.token_idx + 1) * hidden];
        for (d, &yv) in y_row.iter().enumerate() {
            dst[d] += mult * f64::from(yv);
        }
    }

    if let Some(shared) = shared_output {
        if shared.len() != num_tokens * hidden {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "moe.reduce.v1",
                "shared_output shape mismatch",
            ));
        }
        for (slot, &sv) in acc.iter_mut().zip(shared.iter()) {
            if !sv.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "moe.reduce.v1",
                    "non-finite shared expert output",
                ));
            }
            *slot += f64::from(sv);
        }
    }

    Ok(acc.into_iter().map(|v| v as f32).collect())
}

/// End-to-end heterogeneous MoE layer orchestrating `bucket -> gate_up -> down -> reduce`
/// plus optional unweighted shared expert (`Q15`, `Q68`).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_layer(
    x: &[f32],
    num_tokens: usize,
    hidden: usize,
    routes: &[TokenRoute],
    experts: &BTreeMap<u32, ExpertWeights>,
    shared_expert: Option<&ExpertWeights>,
    activation: MoeActivation,
    clamp: ActClampSpec,
    weight_site: RouteWeightSite,
    input_dtype: DType,
    act_quant: Option<ActQuantMode>,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    if x.len() != num_tokens * hidden {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "moe_forward_layer",
            "x shape mismatch",
        ));
    }
    let plan = moe_bucket(num_tokens, routes, experts, cancel)?;
    let mut bucket_outputs = Vec::with_capacity(plan.buckets.len());
    for bucket in &plan.buckets {
        let expert = &experts[&bucket.expert_orig_id];
        let m = bucket.entries.len();
        let mut x_b = Vec::with_capacity(m * hidden);
        let mut w_b = Vec::with_capacity(m);
        for entry in &bucket.entries {
            x_b.extend_from_slice(&x[entry.token_idx * hidden..(entry.token_idx + 1) * hidden]);
            w_b.push(entry.weight);
        }
        let h_b = moe_gate_up(&x_b, m, expert, activation, clamp, act_quant, cancel)?;
        let d_out = moe_down(
            &h_b,
            m,
            &w_b,
            weight_site,
            input_dtype,
            act_quant,
            &expert.down,
            cancel,
        )?;
        bucket_outputs.push(d_out);
    }

    let shared_out = if let Some(shared) = shared_expert {
        let h_s = moe_gate_up(x, num_tokens, shared, activation, clamp, act_quant, cancel)?;
        let ones = vec![1.0_f32; num_tokens];
        let d_s = moe_down(
            &h_s,
            num_tokens,
            &ones,
            RouteWeightSite::AfterDown,
            input_dtype,
            act_quant,
            &shared.down,
            cancel,
        )?;
        Some(d_s.y_bucket)
    } else {
        None
    };

    moe_reduce(
        num_tokens,
        hidden,
        &plan,
        &bucket_outputs,
        shared_out.as_deref(),
        cancel,
    )
}
