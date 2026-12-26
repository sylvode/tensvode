//! Differentiable native trunk BPTT (`D13`, `§6.1–§6.3`, `V12`, `N2`, `C05`): FP64/FP32 central-FD
//! micro-graph, Dense 7-proj + RMSNorm `d_gamma` + SwiGLU + RoPE + GQA + scatter-add + sharded
//! global-LSE CE + frozen quantized view `dX`, `Inkling-2` 3-pass looped MoE shared-LoRA BPTT,
//! composite head registration, post-commit target encoder, and successor collapse audit.

use crate::stream_step::LogicalVisitGrad;
use std::collections::{BTreeMap, BTreeSet};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_model_head::{
    FrozenRouteCostTable, JointChoiceHeadC1, RoutePolicyHead, SpanPooledSemanticHeadC0,
};
use tensvode_model_ir::sha256_hex;
use tensvode_model_jam::{JAM_LORA_SITES, JamLoraGradients, JamResidualPredictor};

pub const PID_STATE_PROJ_W: ParamId = ParamId(7010);
pub const PID_STATE_PROJ_B: ParamId = ParamId(7011);
pub const PID_BRIDGE_GATE: ParamId = ParamId(7037);
pub const PID_JAM_LORA_BASE: u32 = 7100;

pub(crate) fn check(ok: bool, err: CoreError) -> CoreResult<()> {
    if ok { Ok(()) } else { Err(err) }
}
macro_rules! req {
    ($c:expr, $v:ident, $m:expr) => {
        $crate::native_bptt::check($c, CoreError::$v($m))?;
    };
}
pub(crate) use req;

type Res<T> = CoreResult<T>;
type V = Vec<f64>;
type VF = Vec<f32>;
type LmT = Option<(usize, f64)>;
type CeOut = (f64, f64, V, V);
type GqaGeom = (usize, usize, usize, usize, usize, f64);
type GqaEx<'a> = (Option<usize>, Option<&'a [f64]>, Option<(&'a [f64], usize)>);
type Lin = DifferentiableLinearProj;
type Conf = GradientConfluenceAccumulator;
type GM = BpttParamGradMap;
type Taps = Inkling2ForwardTaps;
type SwSv = SavedSwiGlu;
type ICfg = Inkling2LoopedBpttConfig;
type PMan = BTreeMap<ParamId, String>;
pub(crate) fn f64_to_f32(v: &[f64]) -> VF {
    v.iter().map(|&x| x as f32).collect()
}
pub(crate) fn f32_to_f64(v: &[f32]) -> V {
    v.iter().map(|&x| f64::from(x)).collect()
}
pub(crate) fn jam_lora_pid_base(layer: usize, site: &str) -> Option<u32> {
    let i = JAM_LORA_SITES.iter().position(|&s| s == site)?;
    Some(PID_JAM_LORA_BASE + (layer as u32) * 16 + (i as u32) * 2)
}
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}
fn add_vecs(a: &[f64], b: &[f64]) -> V {
    a.iter().zip(b).map(|(&x, &y)| x + y).collect()
}
fn add_scaled(dst: &mut [f64], src: &[f64], sc: f64) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += sc * s;
    }
}
fn alloc_pid(next: &mut u32) -> ParamId {
    let id = ParamId(*next);
    *next += 1;
    id
}
fn sig_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
fn valid_gqa(h: usize, qh: usize, kvh: usize) -> bool {
    qh > 0 && kvh > 0 && qh % kvh == 0 && h > 0 && h % qh == 0 && (h / qh) % 2 == 0
}
pub(crate) fn lse_iter(vals: impl Iterator<Item = f64> + Clone) -> f64 {
    let m = vals.clone().fold(f64::NEG_INFINITY, f64::max);
    m + vals.map(|x| (x - m).exp()).sum::<f64>().ln()
}
fn embed_lookup(table: &[f64], tokens: &[u32], v_sz: usize, h: usize) -> Res<V> {
    let mut out = Vec::with_capacity(tokens.len() * h);
    for &tok in tokens {
        let idx = tok as usize;
        req! { idx < v_sz, InvalidLayout, "token ID exceeds vocab_size" }
        out.extend_from_slice(&table[idx * h..(idx + 1) * h]);
    }
    Ok(out)
}
fn add_ext(dst: &mut V, ext_c: Option<&Conf>, site: TapSiteKind, pass: usize) {
    if let Some(c) = ext_c {
        add_scaled(dst, &c.materialize_site_pass_visit(site, pass, 0), 1.0);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BpttNumericPrecision {
    Fp64,
    Fp32,
    Fp16,
    Bf16,
}
impl BpttNumericPrecision {
    #[must_use]
    pub const fn tolerances(self) -> (f64, f64) {
        match self {
            Self::Fp64 => (1e-7, 1e-5),
            Self::Fp32 => (1e-5, 1e-4),
            Self::Fp16 => (2e-3, 2e-2),
            Self::Bf16 => (1e-2, 5e-2),
        }
    }
}
#[must_use]
pub fn central_fd_step(w: f64) -> f64 {
    1e-5 * 1.0_f64.max(w.abs())
}
#[derive(Clone, Debug, PartialEq)]
pub struct FiniteDiffCheckReport {
    pub precision: BpttNumericPrecision,
    pub checked_elements: usize,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub worst_param_id: ParamId,
}
pub fn verify_analytic_vs_numeric_slice(
    pid: ParamId,
    prec: BpttNumericPrecision,
    pairs: &[(usize, f64, f64)],
) -> Res<FiniteDiffCheckReport> {
    req! { !pairs.is_empty(), Config, "empty FD pairs" }
    let ((atol, rtol), mut ma, mut mr) = (prec.tolerances(), 0.0_f64, 0.0_f64);
    for &(_, a, n) in pairs {
        req! { a.is_finite() && n.is_finite(), NumericalFault, "non-finite FD gradient" }
        let err = (a - n).abs();
        if err > ma {
            (ma, mr) = (err, err / n.abs().max(1e-12));
        }
        req! { err <= atol + rtol * n.abs(), ArtifactVerify, "central FD tolerance exceeded" }
    }
    Ok(FiniteDiffCheckReport {
        precision: prec,
        checked_elements: pairs.len(),
        max_abs_err: ma,
        max_rel_err: mr,
        worst_param_id: pid,
    })
}

#[derive(Clone, Debug, Default)]
pub struct BpttParamGradMap {
    pub grads: BTreeMap<ParamId, V>,
    pub hits: BTreeMap<ParamId, bool>,
}
impl BpttParamGradMap {
    pub fn accumulate(&mut self, pid: ParamId, d: &[f64]) -> Res<()> {
        self.hits.insert(pid, true);
        let slot = self.grads.entry(pid).or_insert_with(|| vec![0.0; d.len()]);
        req! { slot.len() == d.len(), InvalidLayout, "ParamId grad len mismatch" }
        add_scaled(slot, d, 1.0);
        Ok(())
    }
    #[must_use]
    pub fn to_logical_visit_grads(&self, declared: &[ParamId]) -> Vec<LogicalVisitGrad> {
        let mut out = Vec::new();
        for &id in declared {
            if self.hits.get(&id).copied().unwrap_or(false)
                && let Some(g) = self.grads.get(&id)
            {
                out.push(LogicalVisitGrad {
                    logical_param_id: id,
                    hit: true,
                    grad_numerator: f64_to_f32(g),
                });
            }
        }
        out
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct FrozenQuantView {
    pub codes_i8: Vec<i8>,
    pub group_scales: VF,
    pub group_size: usize,
    pub bit_width: u8,
    pub declared_trainable: bool,
    pub quant_sha256: String,
}
#[derive(Clone, Debug, PartialEq)]
pub enum LinearBaseStorage {
    FullPrecision(V, bool),
    FrozenQuantizedView(FrozenQuantView),
}
impl LinearBaseStorage {
    pub fn new_frozen_quantized(c: Vec<i8>, sc: VF, g: usize, b: u8) -> Res<Self> {
        let (n, sha) = (c.len(), Self::compute_quant_digest(&c, &sc, g, b));
        let s = Self::FrozenQuantizedView(FrozenQuantView {
            codes_i8: c,
            group_scales: sc,
            group_size: g,
            bit_width: b,
            declared_trainable: false,
            quant_sha256: sha,
        });
        s.validate(n)?;
        Ok(s)
    }
    #[must_use]
    pub fn compute_quant_digest(c: &[i8], sc: &[f32], g_sz: usize, bits: u8) -> String {
        let mut buf = Vec::with_capacity(16 + c.len() + sc.len() * 4);
        buf.extend_from_slice(&(g_sz as u64).to_le_bytes());
        buf.push(bits);
        buf.extend(c.iter().map(|&v| v as u8));
        for &s in sc {
            buf.extend_from_slice(&s.to_bits().to_le_bytes());
        }
        sha256_hex(&buf)
    }
    pub fn validate(&self, n: usize) -> Res<()> {
        match self {
            Self::FullPrecision(w, _) => {
                req! { w.len() == n && w.iter().all(|v| v.is_finite()), InvalidLayout, "FullPrecision" }
                Ok(())
            }
            Self::FrozenQuantizedView(q) => {
                req! { !q.declared_trainable, Unsupported, "V12: quantized view not trainable" }
                let q4 = q.bit_width == 4 && q.codes_i8.iter().any(|&c| !(-8..=7).contains(&c));
                let sb = q.group_scales.iter().any(|s| !s.is_finite() || *s <= 0.0);
                let ng = q.codes_i8.len().div_ceil(q.group_size.max(1));
                let bw = !matches!(q.bit_width, 4 | 8) || q.group_size == 0;
                req! { !bw && !q4 && !sb && q.codes_i8.len() == n && ng == q.group_scales.len(), InvalidLayout, "QuantView" }
                let (c, sc, gs, b) = (&q.codes_i8, &q.group_scales, q.group_size, q.bit_width);
                req! { Self::compute_quant_digest(c, sc, gs, b) == q.quant_sha256, ArtifactVerify, "quant_sha256" }
                Ok(())
            }
        }
    }
    fn at(&self, i: usize) -> f64 {
        match self {
            Self::FullPrecision(w, _) => w[i],
            Self::FrozenQuantizedView(q) => {
                f64::from(q.codes_i8[i]) * f64::from(q.group_scales[i / q.group_size])
            }
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct LoraAdapterPair {
    pub param_id_a: ParamId,
    pub param_id_b: ParamId,
    pub rank: usize,
    pub alpha: f64,
    pub trainable: bool,
    pub a: V,
    pub b: V,
}
impl LoraAdapterPair {
    pub fn validate(&self, n: usize, m: usize) -> Res<()> {
        let nf = self.a.iter().chain(&self.b).any(|v| !v.is_finite());
        req! { self.rank > 0 && self.alpha.is_finite() && self.alpha > 0.0 && !nf, InvalidLayout, "Lora" }
        req! { self.a.len() == self.rank * n && self.b.len() == m * self.rank, InvalidLayout, "Lora shape" }
        Ok(())
    }
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.alpha / (self.rank as f64)
    }
    fn hidden(&self, xr: &[f64], n: usize) -> V {
        let r = self.rank;
        (0..r).map(|k| dot_f64(&self.a[k * n..][..n], xr)).collect()
    }
    fn bwd(&self, xr: &[f64], dyr: &[f64], dxr: &mut [f64], g: &mut GM) -> Res<()> {
        let (n, sc, r) = (xr.len(), self.scale(), self.rank);
        let (h, mut dh) = (self.hidden(xr, n), vec![0.0_f64; r]);
        let mut dbl = vec![0.0_f64; if self.trainable { self.b.len() } else { 0 }];
        for (o, &go) in dyr.iter().enumerate() {
            add_scaled(&mut dh, &self.b[o * r..][..r], sc * go);
            if self.trainable {
                add_scaled(&mut dbl[o * r..][..r], &h, sc * go);
            }
        }
        let mut da = vec![0.0_f64; if self.trainable { self.a.len() } else { 0 }];
        for (k, &dhk) in dh.iter().enumerate() {
            add_scaled(dxr, &self.a[k * n..][..n], dhk);
            if self.trainable {
                add_scaled(&mut da[k * n..][..n], xr, dhk);
            }
        }
        if self.trainable {
            g.accumulate(self.param_id_a, &da)?;
            g.accumulate(self.param_id_b, &dbl)?;
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct DifferentiableLinearProj {
    pub weight_param_id: Option<ParamId>,
    pub bias_param_id: Option<ParamId>,
    pub in_dim: usize,
    pub out_dim: usize,
    pub base: LinearBaseStorage,
    pub bias: Option<(V, bool)>,
    pub lora: Option<LoraAdapterPair>,
}
impl DifferentiableLinearProj {
    pub fn validate(&self) -> Res<()> {
        req! { self.in_dim > 0 && self.out_dim > 0, InvalidLayout, "linear zero dim" }
        self.base.validate(self.out_dim * self.in_dim)?;
        let tr_b = matches!(self.base, LinearBaseStorage::FullPrecision(_, true));
        req! { !tr_b || self.weight_param_id.is_some(), Config, "trainable base missing ParamId" }
        if let Some((ref b, tr)) = self.bias {
            req! { b.len() == self.out_dim && b.iter().all(|v| v.is_finite()), InvalidLayout, "linear bias" }
            req! { !tr || self.bias_param_id.is_some(), InvalidLayout, "trainable bias missing ParamId" }
        }
        if let Some(ref l) = self.lora {
            l.validate(self.in_dim, self.out_dim)?;
        }
        Ok(())
    }
    pub fn forward_rows(&self, x: &[f64], r: usize) -> Res<V> {
        self.validate()?;
        let (n, m) = (self.in_dim, self.out_dim);
        req! { x.len() == r * n, InvalidLayout, "linear fwd shape mismatch" }
        let mut y = vec![0.0_f64; r * m];
        for ri in 0..r {
            let (xr, yr) = (&x[ri * n..][..n], &mut y[ri * m..][..m]);
            for (o, yo) in yr.iter_mut().enumerate() {
                let b0 = self.bias.as_ref().map_or(0.0, |(b, _)| b[o]);
                *yo = b0 + (0..n).map(|i| self.base.at(o * n + i) * xr[i]).sum::<f64>();
            }
            if let Some(ref l) = self.lora {
                let (sc, h) = (l.scale(), l.hidden(xr, n));
                for (o, yo) in yr.iter_mut().enumerate() {
                    *yo += sc * dot_f64(&l.b[o * l.rank..][..l.rank], &h);
                }
            }
        }
        Ok(y)
    }
    pub fn backward_rows(&self, x: &[f64], dy: &[f64], r: usize, g: &mut GM) -> Res<V> {
        self.validate()?;
        let (n, m) = (self.in_dim, self.out_dim);
        req! { x.len() == r * n && dy.len() == r * m, InvalidLayout, "linear bwd shape mismatch" }
        let mut dx = vec![0.0_f64; r * n];
        let tr_w = matches!(self.base, LinearBaseStorage::FullPrecision(_, true));
        let mut dw = vec![0.0_f64; if tr_w { m * n } else { 0 }];
        for ri in 0..r {
            let (xr, dyr) = (&x[ri * n..][..n], &dy[ri * m..][..m]);
            let dxr = &mut dx[ri * n..][..n];
            if let (Some((_, true)), Some(bid)) = (&self.bias, self.bias_param_id) {
                g.accumulate(bid, dyr)?;
            }
            for (o, &go) in dyr.iter().enumerate() {
                if go != 0.0 {
                    if tr_w {
                        add_scaled(&mut dw[o * n..][..n], xr, go);
                    }
                    for (i, dxi) in dxr.iter_mut().enumerate() {
                        *dxi += self.base.at(o * n + i) * go;
                    }
                }
            }
            if let Some(ref l) = self.lora {
                l.bwd(xr, dyr, dxr, g)?;
            }
        }
        if let (true, Some(wid)) = (tr_w, self.weight_param_id) {
            g.accumulate(wid, &dw)?;
        }
        Ok(dx)
    }
}

fn rmsnorm_fwd(x: &[f64], gamma: &[f64], eps: f64) -> (V, V) {
    let (dim, rows) = (gamma.len(), x.len() / gamma.len());
    let (mut y, mut inv_rms) = (vec![0.0; rows * dim], vec![0.0; rows]);
    for r in 0..rows {
        let xr = &x[r * dim..][..dim];
        inv_rms[r] = 1.0 / (dot_f64(xr, xr) / (dim as f64) + eps).sqrt();
        for d in 0..dim {
            y[r * dim + d] = xr[d] * inv_rms[r] * gamma[d];
        }
    }
    (y, inv_rms)
}
fn rmsnorm_bwd(x: &[f64], gamma: &[f64], inv_rms: &[f64], dy: &[f64]) -> (V, V) {
    let (dim, rows) = (gamma.len(), inv_rms.len());
    let (mut dx, mut dg) = (vec![0.0; rows * dim], vec![0.0; dim]);
    for r in 0..rows {
        let (xr, dyr, inv) = (&x[r * dim..][..dim], &dy[r * dim..][..dim], inv_rms[r]);
        let mut ux = 0.0;
        for d in 0..dim {
            dg[d] += dyr[d] * xr[d] * inv;
            ux += dyr[d] * gamma[d] * xr[d] * inv;
        }
        let mu = ux / (dim as f64);
        for d in 0..dim {
            dx[r * dim + d] = inv * (dyr[d] * gamma[d] - xr[d] * inv * mu);
        }
    }
    (dx, dg)
}
fn rope_apply(buf: &[f64], g: GqaGeom, heads: usize, inv: bool) -> V {
    let (batch, seq, _, _, hd, th) = g;
    let (mut out, sg) = (buf.to_vec(), if inv { -1.0 } else { 1.0 });
    for r in 0..(batch * seq) {
        for p in 0..(hd / 2) {
            let ang = ((r % seq) as f64) * th.powf(-(2.0 * (p as f64)) / (hd as f64));
            let (c, s) = (ang.cos(), sg * ang.sin());
            for h in 0..heads {
                let i = (r * heads + h) * hd + 2 * p;
                (out[i], out[i + 1]) = (buf[i] * c - buf[i + 1] * s, buf[i] * s + buf[i + 1] * c);
            }
        }
    }
    out
}
fn short_conv_fwd(x: &[f64], cv: &(V, V), batch: usize, seq: usize, k_sz: usize) -> V {
    let dim = cv.1.len();
    let mut y = vec![0.0_f64; batch * seq * dim];
    for r in 0..(batch * seq) {
        let (b, t, yr) = (r / seq, r % seq, &mut y[r * dim..][..dim]);
        yr.copy_from_slice(&cv.1);
        for k in 0..k_sz.min(t + 1) {
            let xp = &x[(b * seq + (t - k)) * dim..][..dim];
            for d in 0..dim {
                yr[d] += cv.0[d * k_sz + k] * xp[d];
            }
        }
    }
    y
}
fn short_conv_bwd(w: &[f64], dy: &[f64], batch: usize, seq: usize, k_sz: usize) -> V {
    let dim = w.len() / k_sz;
    let mut dx = vec![0.0_f64; batch * seq * dim];
    for r in 0..(batch * seq) {
        let (b, t, dyr) = (r / seq, r % seq, &dy[r * dim..][..dim]);
        for k in 0..k_sz.min(t + 1) {
            let dst = &mut dx[(b * seq + (t - k)) * dim..][..dim];
            for d in 0..dim {
                dst[d] += dyr[d] * w[d * k_sz + k];
            }
        }
    }
    dx
}

#[derive(Clone, Debug)]
struct SavedAttn(V, V, V, V, Vec<(usize, V)>, V);

fn gqa_fwd(x_in: &[f64], p: &[Lin; 4], g: GqaGeom, ex: GqaEx<'_>) -> Res<(V, SavedAttn)> {
    let (batch, seq, q_h, kv_h, hd, _) = g;
    let (rows, grp, sc) = (batch * seq, q_h / kv_h, 1.0 / (hd as f64).sqrt());
    let qr = rope_apply(&p[0].forward_rows(x_in, rows)?, g, q_h, false);
    let kr = rope_apply(&p[1].forward_rows(x_in, rows)?, g, kv_h, false);
    let v = p[2].forward_rows(x_in, rows)?;
    let mut ao = vec![0.0_f64; rows * q_h * hd];
    let mut probs = Vec::with_capacity(rows * q_h);
    for idx in 0..(rows * q_h) {
        let (r, qh) = (idx / q_h, idx % q_h);
        let (b, t, kvh) = (r / seq, r % seq, qh / grp);
        let s0 = ex.0.map_or(0, |w| (t + 1).saturating_sub(w.max(1)));
        let qs = &qr[idx * hd..][..hd];
        let mut ms = ex.1.map_or(f64::NEG_INFINITY, |sk| sk[qh]);
        let mut scores = Vec::with_capacity(t - s0 + 1);
        for s in s0..=t {
            let mut val = dot_f64(qs, &kr[((b * seq + s) * kv_h + kvh) * hd..][..hd]) * sc;
            if let Some((rb, mr)) = ex.2 {
                val += rb[qh * mr + (t - s).min(mr - 1)];
            }
            ms = ms.max(val);
            scores.push(val);
        }
        let mut exps: V = scores.into_iter().map(|s| (s - ms).exp()).collect();
        let z = exps.iter().sum::<f64>() + ex.1.map_or(0.0, |s| (s[qh] - ms).exp());
        let os = &mut ao[idx * hd..][..hd];
        for (off, e) in exps.iter_mut().enumerate() {
            *e /= z;
            add_scaled(os, &v[((b * seq + s0 + off) * kv_h + kvh) * hd..][..hd], *e);
        }
        probs.push((s0, exps));
    }
    let sv = SavedAttn(x_in.to_vec(), qr, kr, v, probs, ao);
    Ok((p[3].forward_rows(&sv.5, rows)?, sv))
}
fn gqa_bwd(sv: &SavedAttn, dy: &[f64], p: &[Lin; 4], g: GqaGeom, gr: &mut GM) -> Res<V> {
    let (batch, seq, q_h, kv_h, hd, _) = g;
    let (rows, grp, sc) = (batch * seq, q_h / kv_h, 1.0 / (hd as f64).sqrt());
    let d_ao = p[3].backward_rows(&sv.5, dy, rows, gr)?;
    let (mut dqr, mut dkr) = (vec![0.0; sv.1.len()], vec![0.0; sv.2.len()]);
    let mut dv = vec![0.0; sv.3.len()];
    for idx in 0..(rows * q_h) {
        let (r, qh) = (idx / q_h, idx % q_h);
        let (b, kvh, s0, pr) = (r / seq, qh / grp, sv.4[idx].0, &sv.4[idx].1);
        let (go, qs) = (&d_ao[idx * hd..][..hd], &sv.1[idx * hd..][..hd]);
        let mut dps = vec![0.0_f64; pr.len()];
        for (off, &prob) in pr.iter().enumerate() {
            let v_off = ((b * seq + s0 + off) * kv_h + kvh) * hd;
            add_scaled(&mut dv[v_off..][..hd], go, prob);
            dps[off] = dot_f64(go, &sv.3[v_off..][..hd]);
        }
        let (dp_dot, dqs) = (dot_f64(pr, &dps), &mut dqr[idx * hd..][..hd]);
        for (off, (&prob, &dp)) in pr.iter().zip(&dps).enumerate() {
            let k_off = ((b * seq + s0 + off) * kv_h + kvh) * hd;
            let s_g = prob * (dp - dp_dot) * sc;
            add_scaled(dqs, &sv.2[k_off..][..hd], s_g);
            add_scaled(&mut dkr[k_off..][..hd], qs, s_g);
        }
    }
    let dx_q = p[0].backward_rows(&sv.0, &rope_apply(&dqr, g, q_h, true), rows, gr)?;
    let dx_k = p[1].backward_rows(&sv.0, &rope_apply(&dkr, g, kv_h, true), rows, gr)?;
    let dx_v = p[2].backward_rows(&sv.0, &dv, rows, gr)?;
    Ok(add_vecs(&add_vecs(&dx_q, &dx_k), &dx_v))
}
fn silu_and_grad(x: f64) -> (f64, f64) {
    let sig = sig_f64(x);
    (x * sig, sig * (1.0 + x * (1.0 - sig)))
}

#[derive(Clone, Debug)]
pub struct SavedSwiGlu(pub V, pub V, pub V);
#[derive(Clone, Debug)]
pub struct SwiGluMlp {
    pub projs: [Lin; 3],
}
impl SwiGluMlp {
    #[must_use]
    pub fn new(g: Lin, u: Lin, d: Lin) -> Self {
        Self { projs: [g, u, d] }
    }
    pub fn forward_rows(&self, x: &[f64], rows: usize) -> Res<(V, SwSv)> {
        let g = self.projs[0].forward_rows(x, rows)?;
        let u = self.projs[1].forward_rows(x, rows)?;
        let m: V = (0..g.len()).map(|i| silu_and_grad(g[i]).0 * u[i]).collect();
        Ok((self.projs[2].forward_rows(&m, rows)?, SavedSwiGlu(g, u, m)))
    }
    pub fn backward_rows(&self, x: &[f64], s: &SwSv, dy: &[f64], r: usize, g: &mut GM) -> Res<V> {
        let dm = self.projs[2].backward_rows(&s.2, dy, r, g)?;
        let (mut dg, mut du) = (vec![0.0_f64; s.0.len()], vec![0.0_f64; s.1.len()]);
        for i in 0..dm.len() {
            let (sg, dsg) = silu_and_grad(s.0[i]);
            (du[i], dg[i]) = (dm[i] * sg, dm[i] * s.1[i] * dsg);
        }
        let d0 = self.projs[0].backward_rows(x, &dg, r, g)?;
        Ok(add_vecs(&d0, &self.projs[1].backward_rows(x, &du, r, g)?))
    }
}

pub fn sharded_global_lse_cross_entropy_fwd_bwd(
    hidden: &[f64],
    lm_w: &[f64],
    targets: &[LmT],
    v_sz: usize,
    h: usize,
    n_sh: usize,
    norm: bool,
) -> Res<CeOut> {
    let rows = targets.len();
    req! { v_sz > 0 && h > 0 && n_sh > 0 && hidden.len() == rows * h && lm_w.len() == v_sz * h, InvalidLayout, "CE dims" }
    let v_sum: f64 = targets.iter().filter_map(|t| t.map(|(_, w)| w)).sum();
    req! { v_sum.is_finite() && v_sum >= 0.0, NumericalFault, "invalid LM target weight sum" }
    if v_sum == 0.0 {
        return Ok((0.0, 0.0, vec![0.0; rows * h], vec![0.0; v_sz * h]));
    }
    let (ck, inv_d) = (v_sz.div_ceil(n_sh), if norm { 1.0 / v_sum } else { 1.0 });
    let (mut loss_acc, mut dh, mut dw) = (0.0, vec![0.0; rows * h], vec![0.0; v_sz * h]);
    for (r, tgt_opt) in targets.iter().enumerate() {
        let Some((tt, wt)) = *tgt_opt else { continue };
        req! { tt < v_sz && wt.is_finite() && wt >= 0.0, InvalidLayout, "invalid LM target" }
        if wt == 0.0 {
            continue;
        }
        let hr = &hidden[r * h..][..h];
        let lg: V = (0..v_sz)
            .map(|v| dot_f64(&lm_w[v * h..][..h], hr))
            .collect();
        let mut sl = Vec::with_capacity(n_sh);
        for s in (0..n_sh).filter(|&s| s * ck < v_sz) {
            sl.push(lse_iter(
                lg[s * ck..((s + 1) * ck).min(v_sz)].iter().copied(),
            ));
        }
        let g_lse = lse_iter(sl.into_iter());
        loss_acc += wt * (g_lse - lg[tt]) * inv_d;
        let dhr = &mut dh[r * h..][..h];
        for (v, &lv) in lg.iter().enumerate() {
            let gl = wt * inv_d * ((lv - g_lse).exp() - if v == tt { 1.0 } else { 0.0 });
            add_scaled(&mut dw[v * h..][..h], hr, gl);
            add_scaled(dhr, &lm_w[v * h..][..h], gl);
        }
    }
    Ok((loss_acc, v_sum, dh, dw))
}
pub(crate) fn sharded_ce(hid: &[f64], w: &[f64], t: &[LmT], sh: usize, nm: bool) -> Res<CeOut> {
    let h = hid.len().checked_div(t.len()).unwrap_or(0);
    let v = w.len().checked_div(h).unwrap_or(0);
    sharded_global_lse_cross_entropy_fwd_bwd(hid, w, t, v, h, sh, nm)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TapSiteKind {
    Loop1RawH1,
    Loop1RmsNorm,
    EpiloguePostMixNorm,
}
impl TapSiteKind {
    #[must_use]
    pub const fn coord(self, s: usize, t: usize, p: usize, v: usize) -> ActivationTapCoord {
        ActivationTapCoord {
            sample: s,
            token: t,
            site: self,
            pass: p,
            visit: v,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ActivationTapCoord {
    pub sample: usize,
    pub token: usize,
    pub site: TapSiteKind,
    pub pass: usize,
    pub visit: usize,
}

#[derive(Clone, Debug)]
pub struct GradientConfluenceAccumulator {
    pub hidden_dim: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    adjoints: BTreeMap<ActivationTapCoord, V>,
}
impl GradientConfluenceAccumulator {
    #[must_use]
    pub fn new(batch_size: usize, seq_len: usize, hidden_dim: usize) -> Self {
        Self {
            hidden_dim,
            batch_size,
            seq_len,
            adjoints: BTreeMap::new(),
        }
    }
    pub fn inject(&mut self, c: ActivationTapCoord, dh: &[f64]) -> Res<()> {
        let h = self.hidden_dim;
        req! { c.sample < self.batch_size && c.token < self.seq_len && c.pass > 0, InvalidLayout, "tap coord" }
        req! { dh.len() == h && dh.iter().all(|v| v.is_finite()), InvalidLayout, "tap dh" }
        let e = self.adjoints.entry(c).or_insert_with(|| vec![0.0; h]);
        add_scaled(e, dh, 1.0);
        Ok(())
    }
    pub fn inject_f32(&mut self, c: ActivationTapCoord, dh: &[f32], sc: f64) -> Res<()> {
        self.inject(c, &dh.iter().map(|&x| f64::from(x) * sc).collect::<V>())
    }
    pub fn merge_scaled(&mut self, src: &Self, sc: f64) {
        let h = self.hidden_dim;
        for (&c, vec) in &src.adjoints {
            let e = self.adjoints.entry(c).or_insert_with(|| vec![0.0; h]);
            add_scaled(e, vec, sc);
        }
    }
    #[must_use]
    pub fn materialize_site_pass_visit(&self, site: TapSiteKind, pass: usize, visit: usize) -> V {
        let h = self.hidden_dim;
        let mut buf = vec![0.0_f64; self.batch_size * self.seq_len * h];
        for (&c, vec) in &self.adjoints {
            if c.site == site && c.pass == pass && c.visit == visit {
                let off = (c.sample * self.seq_len + c.token) * h;
                add_scaled(&mut buf[off..off + h], vec, 1.0);
            }
        }
        buf
    }
}

struct SimpleLcg(u64);
impl SimpleLcg {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next_f64(&mut self, sc: f64) -> f64 {
        let c = 1_442_695_040_888_963_407;
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(c);
        ((((self.0 >> 11) as f64) / ((1_u64 << 53) as f64)) * 2.0 - 1.0) * sc
    }
    fn vec(&mut self, n: usize, sc: f64) -> V {
        (0..n).map(|_| self.next_f64(sc)).collect()
    }
    fn proj(&mut self, w: Option<ParamId>, b: Option<ParamId>, n: usize, m: usize, t: bool) -> Lin {
        let sc = (1.0 / (n as f64).sqrt()) * 0.35;
        DifferentiableLinearProj {
            weight_param_id: w,
            bias_param_id: b,
            in_dim: n,
            out_dim: m,
            base: LinearBaseStorage::FullPrecision(self.vec(m * n, sc), t),
            bias: b.map(|_| (self.vec(m, 0.05), t)),
            lora: None,
        }
    }
    fn lora_proj(&mut self, n: usize, m: usize, ls: Option<(&mut u32, usize, f64)>) -> Lin {
        let mut p = self.proj(None, None, n, m, false);
        if let Some((pid, r, alpha)) = ls {
            p.lora = Some(LoraAdapterPair {
                param_id_a: alloc_pid(pid),
                param_id_b: alloc_pid(pid),
                rank: r,
                alpha,
                trainable: true,
                a: self.vec(r * n, (1.0 / (n as f64).sqrt()) * 0.25),
                b: self.vec(m * r, 0.12),
            });
        }
        p
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DenseMicroGraphConfig {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub num_layers: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub rms_eps: f64,
    pub rope_theta: f64,
    pub vocab_shards: usize,
    pub tied_lm_head: bool,
    pub include_proj_biases: bool,
    pub compute_rmsnorm_d_gamma: bool,
}
impl DenseMicroGraphConfig {
    #[must_use]
    pub const fn spec_default() -> Self {
        Self {
            vocab_size: 256,
            hidden_dim: 64,
            ffn_dim: 128,
            num_layers: 4,
            q_heads: 4,
            kv_heads: 2,
            rms_eps: 1e-5,
            rope_theta: 10_000.0,
            vocab_shards: 3,
            tied_lm_head: true,
            include_proj_biases: true,
            compute_rmsnorm_d_gamma: true,
        }
    }
    pub fn validate(&self, full_param: bool) -> Res<()> {
        req! { self.vocab_size > 0 && self.ffn_dim > 0 && self.num_layers > 0 && self.vocab_shards > 0, Config, "Dense cfg" }
        req! { valid_gqa(self.hidden_dim, self.q_heads, self.kv_heads), Config, "Dense GQA" }
        req! { !full_param || self.compute_rmsnorm_d_gamma, Unsupported, "V12: needs RMSNorm d_gamma" }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct RmsNormParam {
    pub id: ParamId,
    pub gamma: V,
    pub trainable: bool,
}
impl RmsNormParam {
    fn seeded(pid: &mut u32, h: usize, trainable: bool, rng: &mut SimpleLcg) -> Self {
        Self {
            id: alloc_pid(pid),
            gamma: (0..h).map(|_| 1.0 + rng.next_f64(0.1)).collect(),
            trainable,
        }
    }
    fn bwd(&self, x: &[f64], inv: &[f64], dy: &[f64], cg: bool, g: &mut GM) -> Res<V> {
        let (dx, dg) = rmsnorm_bwd(x, &self.gamma, inv, dy);
        if self.trainable && cg {
            g.accumulate(self.id, &dg)?;
        }
        Ok(dx)
    }
}

#[derive(Clone, Debug)]
pub struct DenseTransformerLayer {
    pub norms: [RmsNormParam; 2],
    pub attn: [Lin; 4],
    pub mlp: SwiGluMlp,
}
#[derive(Clone, Debug)]
pub struct DenseTransformerMicroGraph {
    pub cfg: DenseMicroGraphConfig,
    pub embed_param_id: ParamId,
    pub embed_tokens: V,
    pub embed_trainable: bool,
    pub layers: Vec<DenseTransformerLayer>,
    pub final_norm: RmsNormParam,
    pub untied_lm_head: Option<(ParamId, V)>,
    pub lm_head_trainable: bool,
}
impl DenseTransformerMicroGraph {
    pub fn new_seeded(cfg: DenseMicroGraphConfig, seed: u64, full: bool) -> Res<Self> {
        cfg.validate(full)?;
        let (mut rng, mut pid, h) = (SimpleLcg::new(seed), 1000_u32, cfg.hidden_dim);
        let kv_d = cfg.kv_heads * (h / cfg.q_heads);
        let (ffn, ib) = (cfg.ffn_dim, cfg.include_proj_biases);
        let mk = |n, m, p: &mut u32, r: &mut SimpleLcg| {
            r.proj(Some(alloc_pid(p)), ib.then(|| alloc_pid(p)), n, m, full)
        };
        let (eid, emb) = (alloc_pid(&mut pid), rng.vec(cfg.vocab_size * h, 0.25));
        let layers = (0..cfg.num_layers)
            .map(|_| DenseTransformerLayer {
                norms: [
                    RmsNormParam::seeded(&mut pid, h, full, &mut rng),
                    RmsNormParam::seeded(&mut pid, h, full, &mut rng),
                ],
                attn: [h, kv_d, kv_d, h].map(|m| mk(h, m, &mut pid, &mut rng)),
                mlp: SwiGluMlp {
                    projs: [(h, ffn), (h, ffn), (ffn, h)]
                        .map(|(n, m)| mk(n, m, &mut pid, &mut rng)),
                },
            })
            .collect();
        let fnm = RmsNormParam::seeded(&mut pid, h, full, &mut rng);
        let untied =
            (!cfg.tied_lm_head).then(|| (alloc_pid(&mut pid), rng.vec(cfg.vocab_size * h, 0.2)));
        Ok(Self {
            cfg,
            embed_param_id: eid,
            embed_tokens: emb,
            embed_trainable: full,
            layers,
            final_norm: fnm,
            untied_lm_head: untied,
            lm_head_trainable: full,
        })
    }
    pub fn forward_backward(
        &self,
        tokens: &[u32],
        batch: usize,
        seq: usize,
        lm_t: &[LmT],
        ext_c: Option<&Conf>,
        norm_lm: bool,
    ) -> Res<(f64, V, GM)> {
        let c = &self.cfg;
        c.validate(self.embed_trainable)?;
        let (rows, h, qh, kvh) = (batch * seq, c.hidden_dim, c.q_heads, c.kv_heads);
        let (eps, cg, v_sz) = (c.rms_eps, c.compute_rmsnorm_d_gamma, c.vocab_size);
        req! { batch > 0 && seq > 0 && tokens.len() == rows && lm_t.len() == rows, InvalidLayout, "Dense shape" }
        let geom: GqaGeom = (batch, seq, qh, kvh, h / qh, c.rope_theta);
        let mut x = embed_lookup(&self.embed_tokens, tokens, v_sz, h)?;
        struct Sv(V, V, SavedAttn, V, V, V, SwSv);
        let mut saved = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let (xna, ia) = rmsnorm_fwd(&x, &l.norms[0].gamma, eps);
            let (op, at) = gqa_fwd(&xna, &l.attn, geom, (None, None, None))?;
            let xm = add_vecs(&x, &op);
            let (xnf, ifn) = rmsnorm_fwd(&xm, &l.norms[1].gamma, eps);
            let (mo, ms) = l.mlp.forward_rows(&xnf, rows)?;
            let xn = add_vecs(&xm, &mo);
            saved.push(Sv(x, ia, at, xm, ifn, xnf, ms));
            x = xn;
        }
        let (fh, inv_f) = rmsnorm_fwd(&x, &self.final_norm.gamma, eps);
        let (lm_id, lm_w): (ParamId, &[f64]) = match (&self.untied_lm_head, c.tied_lm_head) {
            (_, true) => (self.embed_param_id, &self.embed_tokens),
            (Some((id, w)), false) => (*id, w),
            (None, false) => return Err(CoreError::InvalidLayout("no lm_head")),
        };
        let (loss, lmv, mut df, dw_lm) = sharded_ce(&fh, lm_w, lm_t, c.vocab_shards, norm_lm)?;
        add_ext(&mut df, ext_c, TapSiteKind::EpiloguePostMixNorm, 1);
        let mut grads = GM::default();
        if lmv > 0.0 && self.lm_head_trainable {
            grads.accumulate(lm_id, &dw_lm)?;
        }
        let mut dx = self.final_norm.bwd(&x, &inv_f, &df, cg, &mut grads)?;
        for (l, sv) in self.layers.iter().zip(saved.iter()).rev() {
            let dx_m = l.mlp.backward_rows(&sv.5, &sv.6, &dx, rows, &mut grads)?;
            let d_xm = add_vecs(&dx, &l.norms[1].bwd(&sv.3, &sv.4, &dx_m, cg, &mut grads)?);
            let d_xna = gqa_bwd(&sv.2, &d_xm, &l.attn, geom, &mut grads)?;
            let n0 = l.norms[0].bwd(&sv.0, &sv.1, &d_xna, cg, &mut grads)?;
            dx = add_vecs(&d_xm, &n0);
        }
        if self.embed_trainable {
            let mut de = vec![0.0_f64; v_sz * h];
            for (pos, &tok) in tokens.iter().enumerate() {
                add_scaled(&mut de[(tok as usize) * h..][..h], &dx[pos * h..][..h], 1.0);
            }
            grads.accumulate(self.embed_param_id, &de)?;
        }
        Ok((loss, fh, grads))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InklingTrainingPathKind {
    NativeSequenceLoopedBptt,
    SimplifiedControlBaselineOnly,
}
impl InklingTrainingPathKind {
    pub fn validate_for_native_joint(self) -> Res<()> {
        req! { self == Self::NativeSequenceLoopedBptt, Unsupported, "SimplifiedControlBaselineOnly forbidden" }
        Ok(())
    }
}
pub fn run_simplified_wq_tanh_wo_control_baseline_only(
    p: &[f64],
    wq: &[f64],
    wo: &[f64],
    d: usize,
) -> Res<V> {
    req! { d > 0 && p.len() == d && wq.len() == d * d && wo.len() == d * d, InvalidLayout, "simplified shape" }
    let mut mid = Vec::with_capacity(d);
    for o in 0..d {
        mid.push(dot_f64(&wq[o * d..][..d], p).tanh());
    }
    Ok((0..d).map(|o| dot_f64(&wo[o * d..][..d], &mid)).collect())
}

#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2LoopedBpttConfig {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub expert_ffn_dim: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub loop_passes: usize,
    pub swa_window: usize,
    pub conv_kernel: usize,
    pub max_rel_dist: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub lora_rank: usize,
    pub lora_alpha: f64,
    pub rms_eps: f64,
    pub rope_theta: f64,
    pub vocab_shards: usize,
}
impl Inkling2LoopedBpttConfig {
    #[must_use]
    pub const fn micro_default() -> Self {
        Self {
            vocab_size: 256,
            hidden_dim: 64,
            expert_ffn_dim: 128,
            q_heads: 4,
            kv_heads: 2,
            loop_passes: 3,
            swa_window: 6,
            conv_kernel: 4,
            max_rel_dist: 8,
            num_experts: 4,
            top_k: 2,
            lora_rank: 8,
            lora_alpha: 16.0,
            rms_eps: 1e-5,
            rope_theta: 10_000.0,
            vocab_shards: 3,
        }
    }
    pub fn validate(&self) -> Res<()> {
        req! { self.vocab_size > 0 && self.expert_ffn_dim > 0 && self.swa_window > 0, Config, "Inkling2 dims" }
        req! { self.max_rel_dist > 0 && self.lora_rank > 0 && self.loop_passes >= 2, Config, "Inkling2 loop" }
        req! { (1..=4).contains(&self.conv_kernel) && self.num_experts >= 2, Config, "Inkling2 conv/moe" }
        req! { self.top_k > 0 && self.top_k <= self.num_experts && valid_gqa(self.hidden_dim, self.q_heads, self.kv_heads), Config, "Inkling2 GQA" }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Inkling2LoopedMicroGraph {
    pub cfg: Inkling2LoopedBpttConfig,
    pub path_kind: InklingTrainingPathKind,
    pub embed_tokens: V,
    pub prelude_proj: Lin,
    pub norms: [V; 5],
    pub core_conv: (V, V),
    pub core_attn: [Lin; 4],
    pub attn_bias: (V, V),
    pub core_router_w: V,
    pub core_experts: Vec<SwiGluMlp>,
    pub loop_gate_param_id: ParamId,
    pub loop_gate_logits: V,
    pub loop_gate_trainable: bool,
    pub lm_head_weights: V,
}
#[derive(Clone, Debug)]
pub struct Inkling2ForwardTaps {
    pub loop1_raw_h1: V,
    pub loop1_rms_norm: V,
    pub epilogue_post_mix_norm: V,
    pub min_topk_boundary_margin: f64,
}
impl Inkling2ForwardTaps {
    #[must_use]
    pub fn slice_f32(&self, site: TapSiteKind, row: usize, h: usize) -> VF {
        let src = match site {
            TapSiteKind::Loop1RawH1 => &self.loop1_raw_h1,
            TapSiteKind::Loop1RmsNorm => &self.loop1_rms_norm,
            TapSiteKind::EpiloguePostMixNorm => &self.epilogue_post_mix_norm,
        };
        f64_to_f32(&src[row * h..(row + 1) * h])
    }
}

impl Inkling2LoopedMicroGraph {
    pub fn new_seeded_shared_lora(cfg: ICfg, s: u64, ex: &[usize]) -> Res<Self> {
        cfg.validate()?;
        let (mut rng, mut pid, h) = (SimpleLcg::new(s), 5000_u32, cfg.hidden_dim);
        let kv_d = cfg.kv_heads * (h / cfg.q_heads);
        let (ffn, r, a) = (cfg.expert_ffn_dim, cfg.lora_rank, cfg.lora_alpha);
        let ml = |n, m, on: bool, p: &mut u32, rg: &mut SimpleLcg| {
            rg.lora_proj(n, m, on.then_some((p, r, a)))
        };
        let core_attn = [(h, true), (kv_d, false), (kv_d, false), (h, true)]
            .map(|(m, on)| ml(h, m, on, &mut pid, &mut rng));
        let core_experts = (0..cfg.num_experts)
            .map(|e| SwiGluMlp {
                projs: [(h, ffn), (h, ffn), (ffn, h)]
                    .map(|(n, m)| ml(n, m, ex.contains(&e), &mut pid, &mut rng)),
            })
            .collect();
        let rw: V = (0..cfg.num_experts * h)
            .map(|i| 0.45 * (((i / h + 1) * (i % h + 3)) as f64).sin() + rng.next_f64(0.15))
            .collect();
        let gid = alloc_pid(&mut pid);
        let n1: V = (0..h).map(|_| 1.0 + rng.next_f64(0.05)).collect();
        let n2: V = (0..h).map(|_| 1.0 + rng.next_f64(0.05)).collect();
        let ab0 = rng.vec(cfg.q_heads, 0.2);
        let ab1 = rng.vec(cfg.q_heads * cfg.max_rel_dist, 0.15);
        Ok(Self {
            embed_tokens: rng.vec(cfg.vocab_size * h, 0.3),
            prelude_proj: ml(h, h, false, &mut pid, &mut rng),
            norms: [vec![1.0; h], n1, n2, vec![1.0; h], vec![1.0; h]],
            core_conv: (rng.vec(h * cfg.conv_kernel, 0.35), rng.vec(h, 0.05)),
            core_attn,
            attn_bias: (ab0, ab1),
            core_router_w: rw,
            core_experts,
            loop_gate_param_id: gid,
            loop_gate_logits: rng.vec((cfg.loop_passes - 1) * h, 0.3),
            loop_gate_trainable: true,
            lm_head_weights: rng.vec(cfg.vocab_size * h, 0.25),
            path_kind: InklingTrainingPathKind::NativeSequenceLoopedBptt,
            cfg,
        })
    }
    fn route_topk(&self, xr: &[f64]) -> (Vec<usize>, V, f64) {
        let (h, ne, tk) = (self.cfg.hidden_dim, self.cfg.num_experts, self.cfg.top_k);
        let mut rl: Vec<_> = (0..ne)
            .map(|e| (e, dot_f64(&self.core_router_w[e * h..][..h], xr)))
            .collect();
        rl.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let margin = rl.get(tk).map_or(f64::INFINITY, |x| rl[tk - 1].1 - x.1);
        let exps: V = rl[..tk].iter().map(|t| (t.1 - rl[0].1).exp()).collect();
        let z: f64 = exps.iter().sum();
        let ids = rl[..tk].iter().map(|t| t.0).collect();
        (ids, exps.into_iter().map(|e| e / z).collect(), margin)
    }
    pub(crate) fn eval_taps(&self, t: &[u32], b: usize, s: usize, lm: &[LmT]) -> Res<Taps> {
        let r = self.forward_and_optional_backward(t, b, s, lm, None, false, false)?;
        Ok(r.1)
    }
    pub(crate) fn bptt_conf(&self, t: &[u32], b: usize, s: usize, c: &Conf) -> Res<GM> {
        let r =
            self.forward_and_optional_backward(t, b, s, &vec![None; b * s], Some(c), true, false)?;
        Ok(r.2)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn forward_and_optional_backward(
        &self,
        tokens: &[u32],
        batch: usize,
        seq: usize,
        lm_t: &[LmT],
        ext_c: Option<&Conf>,
        run_bwd: bool,
        norm_lm: bool,
    ) -> Res<(f64, Taps, GM)> {
        self.path_kind.validate_for_native_joint()?;
        let c = &self.cfg;
        c.validate()?;
        let (rows, h, lp) = (batch * seq, c.hidden_dim, c.loop_passes);
        let (qh, kvh, eps, k_sz) = (c.q_heads, c.kv_heads, c.rms_eps, c.conv_kernel);
        req! { batch > 0 && seq > 0 && tokens.len() == rows && lm_t.len() == rows, InvalidLayout, "Inkling2 shape" }
        let geom: GqaGeom = (batch, seq, qh, kvh, h / qh, c.rope_theta);
        let emb = embed_lookup(&self.embed_tokens, tokens, c.vocab_size, h)?;
        let n0 = rmsnorm_fwd(&emb, &self.norms[0], eps).0;
        let h_pre = add_vecs(&emb, &self.prelude_proj.forward_rows(&n0, rows)?);
        struct SvMoe(Vec<usize>, V, Vec<(V, SwSv)>);
        struct SvPass(V, Option<V>, V, SavedAttn, V, V, V, Vec<SvMoe>, V);
        let (mut passes, mut prev_out, mut min_m) = (Vec::new(), None::<V>, f64::INFINITY);
        let b1 = (self.attn_bias.1.as_slice(), c.max_rel_dist);
        let aex: GqaEx<'_> = (Some(c.swa_window), Some(&self.attn_bias.0), Some(b1));
        for p_i in 0..lp {
            let mut p_in = h_pre.clone();
            let bk = prev_out.take();
            if let Some(ref pv) = bk {
                for i in 0..rows * h {
                    p_in[i] += pv[i] * sig_f64(self.loop_gate_logits[(p_i - 1) * h + (i % h)]);
                }
            }
            let (xna, ia) = rmsnorm_fwd(&p_in, &self.norms[1], eps);
            let co = short_conv_fwd(&xna, &self.core_conv, batch, seq, k_sz);
            let (op, at) = gqa_fwd(&co, &self.core_attn, geom, aex)?;
            let xm = add_vecs(&p_in, &op);
            let (xnm, im) = rmsnorm_fwd(&xm, &self.norms[2], eps);
            let (mut m_out, mut moe) = (vec![0.0_f64; rows * h], Vec::with_capacity(rows));
            for r in 0..rows {
                let xr = &xnm[r * h..][..h];
                let (sel, gw, m) = self.route_topk(xr);
                min_m = min_m.min(m);
                let mut exs = Vec::with_capacity(c.top_k);
                for (&ei, &w) in sel.iter().zip(&gw) {
                    let (ey, sv_e) = self.core_experts[ei].forward_rows(xr, 1)?;
                    add_scaled(&mut m_out[r * h..][..h], &ey, w);
                    exs.push((ey, sv_e));
                }
                moe.push(SvMoe(sel, gw, exs));
            }
            let po = add_vecs(&xm, &m_out);
            prev_out = Some(po.clone());
            passes.push(SvPass(p_in, bk, ia, at, xm, im, xnm, moe, po));
        }
        let (l1_raw, f_po) = (passes[0].8.clone(), &passes[lp - 1].8);
        let (l1_norm, inv_l1) = rmsnorm_fwd(&l1_raw, &self.norms[3], eps);
        let (epi_out, inv_epi) = rmsnorm_fwd(f_po, &self.norms[4], eps);
        let lm_w = &self.lm_head_weights;
        let (loss, _, mut d_epi, _) = sharded_ce(&epi_out, lm_w, lm_t, c.vocab_shards, norm_lm)?;
        let taps = Taps {
            loop1_raw_h1: l1_raw.clone(),
            loop1_rms_norm: l1_norm,
            epilogue_post_mix_norm: epi_out,
            min_topk_boundary_margin: min_m,
        };
        if !run_bwd {
            return Ok((loss, taps, GM::default()));
        }
        add_ext(&mut d_epi, ext_c, TapSiteKind::EpiloguePostMixNorm, lp);
        let (mut d_po, _) = rmsnorm_bwd(f_po, &self.norms[4], &inv_epi, &d_epi);
        let (mut grads, mut d_gates) = (GM::default(), vec![0.0_f64; (lp - 1) * h]);
        for p_i in (0..lp).rev() {
            add_ext(&mut d_po, ext_c, TapSiteKind::Loop1RawH1, p_i + 1);
            if p_i == 0
                && let Some(ec) = ext_c
            {
                let en = ec.materialize_site_pass_visit(TapSiteKind::Loop1RmsNorm, 1, 0);
                if en.iter().any(|&v| v != 0.0) {
                    let dn = rmsnorm_bwd(&l1_raw, &self.norms[3], &inv_l1, &en).0;
                    add_scaled(&mut d_po, &dn, 1.0);
                }
            }
            let (sv, mut d_xnm) = (&passes[p_i], vec![0.0_f64; rows * h]);
            for (r, tm) in sv.7.iter().enumerate() {
                let (xr, dyr) = (&sv.6[r * h..][..h], &d_po[r * h..][..h]);
                let (dxt, mut d_gw) = (&mut d_xnm[r * h..][..h], vec![0.0_f64; c.top_k]);
                for (sl, (&ei, &w)) in tm.0.iter().zip(&tm.1).enumerate() {
                    d_gw[sl] = dot_f64(dyr, &tm.2[sl].0);
                    let dy_s: V = dyr.iter().map(|&v| v * w).collect();
                    let ex = &self.core_experts[ei];
                    let dxe = ex.backward_rows(xr, &tm.2[sl].1, &dy_s, 1, &mut grads)?;
                    add_scaled(dxt, &dxe, 1.0);
                }
                let dwg = dot_f64(&tm.1, &d_gw);
                for (sl, &ei) in tm.0.iter().enumerate() {
                    let rw = &self.core_router_w[ei * h..][..h];
                    add_scaled(dxt, rw, tm.1[sl] * (d_gw[sl] - dwg));
                }
            }
            let d_xm = add_vecs(&d_po, &rmsnorm_bwd(&sv.4, &self.norms[2], &sv.5, &d_xnm).0);
            let d_cv = gqa_bwd(&sv.3, &d_xm, &self.core_attn, geom, &mut grads)?;
            let d_xna = short_conv_bwd(&self.core_conv.0, &d_cv, batch, seq, k_sz);
            let d_pin = add_vecs(&d_xm, &rmsnorm_bwd(&sv.0, &self.norms[1], &sv.2, &d_xna).0);
            d_po = vec![0.0_f64; rows * h];
            if let Some(ref bk) = sv.1 {
                let go = (p_i - 1) * h;
                for i in 0..rows * h {
                    let sg = sig_f64(self.loop_gate_logits[go + (i % h)]);
                    d_po[i] = sg * d_pin[i];
                    d_gates[go + (i % h)] += d_pin[i] * bk[i] * sg * (1.0 - sg);
                }
            }
        }
        if self.loop_gate_trainable {
            grads.accumulate(self.loop_gate_param_id, &d_gates)?;
        }
        Ok((loss, taps, grads))
    }
    fn each_lora(&mut self, mut f: impl FnMut(&str, &mut LoraAdapterPair) -> Res<()>) -> Res<()> {
        for (idx, nm) in [(0, "loop.core.wq"), (3, "loop.core.wo")] {
            if let Some(ref mut lp) = self.core_attn[idx].lora {
                f(nm, lp)?;
            }
        }
        for (e, ex) in self.core_experts.iter_mut().enumerate() {
            for (p, nm) in ex.projs.iter_mut().zip(["w_gate", "w_up", "w_down"]) {
                if let Some(ref mut lp) = p.lora {
                    f(&format!("loop.expert.{e}.{nm}"), lp)?;
                }
            }
        }
        Ok(())
    }
    #[must_use]
    pub fn all_trunk_adapter_params(&self) -> Vec<(ParamId, String, VF, bool)> {
        let (mut c, mut out) = (self.clone(), Vec::new());
        let mut push = |id, s: String, w: &[f64], t| out.push((id, s, f64_to_f32(w), t));
        let _ = c.each_lora(|pfx, lp| {
            push(lp.param_id_a, format!("{pfx}.lora_a"), &lp.a, lp.trainable);
            push(lp.param_id_b, format!("{pfx}.lora_b"), &lp.b, lp.trainable);
            Ok(())
        });
        let gid = self.loop_gate_param_id;
        let (gw, gt) = (&self.loop_gate_logits, self.loop_gate_trainable);
        push(gid, "loop.core.bank_gate".into(), gw, gt);
        out
    }
    #[must_use]
    pub fn frozen_base_tensors(&self) -> Vec<(ParamId, String, VF)> {
        let mut v = Vec::with_capacity(4);
        let mut p = |id, s: &str, w: &[f64]| v.push((ParamId(id), s.into(), f64_to_f32(w)));
        p(9001, "trunk.embed_tokens", &self.embed_tokens);
        p(9002, "trunk.core.conv_w", &self.core_conv.0);
        p(9003, "trunk.core.router_w", &self.core_router_w);
        p(9004, "trunk.lm_head", &self.lm_head_weights);
        v
    }
    pub fn configure_trunk_trainable_manifest(&mut self, man: &PMan) -> Res<()> {
        let all = self.all_trunk_adapter_params();
        let known: BTreeMap<_, _> = all.into_iter().map(|t| (t.0, t.1)).collect();
        for (pid, name) in man {
            req! { !name.contains('*') && !name.contains("all_experts") && known.get(pid) == Some(name), Config, "V12: trunk ParamId" }
        }
        self.each_lora(|_, lp| {
            lp.trainable = man.contains_key(&lp.param_id_a) && man.contains_key(&lp.param_id_b);
            Ok(())
        })?;
        self.loop_gate_trainable = man.contains_key(&self.loop_gate_param_id);
        Ok(())
    }
    pub fn sync_trainable_from_fp32(&mut self, m: &BTreeMap<ParamId, VF>) -> Res<()> {
        let upd = |dst: &mut V, id: ParamId| -> Res<()> {
            if let Some(v) = m.get(&id) {
                req! { v.len() == dst.len(), InvalidLayout, "trunk param len mismatch" }
                *dst = f32_to_f64(v);
            }
            Ok(())
        };
        self.each_lora(|_, lp| {
            upd(&mut lp.a, lp.param_id_a)?;
            upd(&mut lp.b, lp.param_id_b)
        })?;
        upd(&mut self.loop_gate_logits, self.loop_gate_param_id)
    }
}

pub fn c0_choice_loss_and_grads(
    head: &SpanPooledSemanticHeadC0,
    h_state: &[f32],
    cand_embs: &[VF],
    legal_mask: &[bool],
    acceptable: &[usize],
) -> Res<(f64, usize, VF, VF, VF)> {
    head.validate()?;
    let (k, h, a) = (legal_mask.len(), head.hidden_dim, head.action_dim);
    req! { h_state.len() == h && cand_embs.len() == k && cand_embs.iter().all(|e| e.len() == a), InvalidLayout, "C0 shape" }
    let l_cnt = legal_mask.iter().filter(|&&v| v).count();
    if k <= 1 || l_cnt <= 1 {
        return Ok((0.0, 0, vec![0.0; a * h], vec![0.0; a], vec![0.0; h]));
    }
    let hs64 = f32_to_f64(h_state);
    let mut u = Vec::with_capacity(a);
    for d in 0..a {
        let row = f32_to_f64(&head.state_proj[d * h..(d + 1) * h]);
        u.push(f64::from(head.state_bias[d]) + dot_f64(&row, &hs64));
    }
    let mut logits = vec![f64::NEG_INFINITY; k];
    for i in (0..k).filter(|&i| legal_mask[i]) {
        logits[i] = dot_f64(&u, &f32_to_f64(&cand_embs[i]));
    }
    let lse_all = lse_iter((0..k).filter(|&i| legal_mask[i]).map(|i| logits[i]));
    let uniq: BTreeSet<usize> = acceptable.iter().copied().collect();
    req! { uniq.iter().all(|&i| i < k && legal_mask[i]), InvalidLayout, "C0 acceptable index invalid" }
    let lse_a = (!uniq.is_empty()).then(|| lse_iter(uniq.iter().map(|&i| logits[i])));
    let mut loss = lse_a.map_or(0.0, |la| (lse_all - la).max(0.0));
    let (mut du, mut dw, mut dh) = (vec![0.0_f64; a], vec![0.0_f32; a * h], vec![0.0_f64; h]);
    for i in (0..k).filter(|&i| legal_mask[i]) {
        let q = match lse_a {
            None => {
                let inv = 1.0 / (l_cnt as f64);
                loss -= inv * (logits[i] - lse_all);
                inv
            }
            Some(la) if uniq.contains(&i) => (logits[i] - la).exp(),
            Some(_) => 0.0,
        };
        let ce = f32_to_f64(&cand_embs[i]);
        add_scaled(&mut du, &ce, (logits[i] - lse_all).exp() - q);
    }
    for d in 0..a {
        for j in 0..h {
            dw[d * h + j] = (du[d] * hs64[j]) as f32;
            dh[j] += f64::from(head.state_proj[d * h + j]) * du[d];
        }
    }
    Ok((loss, 1, dw, f64_to_f32(&du), f64_to_f32(&dh)))
}

#[derive(Clone, Debug)]
pub struct NativeCompositeHeads {
    pub c1_head: JointChoiceHeadC1,
    pub c0_head: Option<SpanPooledSemanticHeadC0>,
    pub jam_predictor: JamResidualPredictor,
    pub route_head: RoutePolicyHead,
    pub route_cost_table: FrozenRouteCostTable,
    pub frozen_teacher_lm_head: Option<V>,
}
impl NativeCompositeHeads {
    fn visit_vecs(&mut self, mut f: impl FnMut(u32, &str, &mut VF)) {
        f(7001, "head.c1.w_choice", &mut self.c1_head.w_choice);
        if let Some(ref mut c0) = self.c0_head {
            f(7002, "head.c0.state_proj", &mut c0.state_proj);
            f(7003, "head.c0.state_bias", &mut c0.state_bias);
        }
        let jh = &mut self.jam_predictor.jev_head;
        f(7010, "head.jev.state_proj", &mut jh.state_proj);
        f(7011, "head.jev.state_bias", &mut jh.state_bias);
        f(7012, "head.lin.w_z", &mut jh.predictor.w_z);
        f(7013, "head.lin.w_a", &mut jh.predictor.w_a);
        f(7014, "head.lin.bias", &mut jh.predictor.bias);
        let cv = &mut jh.compute_value;
        f(7015, "head.cv.w_val", &mut cv.w_value);
        f(7017, "head.cv.w_comp", &mut cv.w_completion);
        f(7019, "head.cv.w_gain", &mut cv.w_gain);
        f(7021, "head.cv.w_unc", &mut cv.w_uncertainty);
        let ad = &mut self.jam_predictor.adapters;
        f(7030, "head.jam.p_in_w", &mut ad.p_in_weight);
        f(7031, "head.jam.p_in_b", &mut ad.p_in_bias);
        f(7032, "head.jam.p_cond_w", &mut ad.p_cond_weight);
        f(7033, "head.jam.p_cond_b", &mut ad.p_cond_bias);
        f(7034, "head.bridge.u", &mut ad.bridge.u_mat);
        f(7035, "head.bridge.v", &mut ad.bridge.v_mat);
        f(7036, "head.bridge.bias", &mut ad.bridge.bias);
        let rh = &mut self.route_head;
        f(7040, "head.route.sp", &mut rh.state_proj);
        f(7041, "head.route.cp", &mut rh.choice_proj);
        f(7042, "head.route.hw", &mut rh.head_weight);
        f(7043, "head.route.hb", &mut rh.head_bias);
        if let Some(ref mut lora) = self.jam_predictor.lora {
            for (&(l, ref st), sw) in &mut lora.sites {
                if let Some(b) = jam_lora_pid_base(l, st) {
                    f(b, &format!("head.jam.l{l}.{st}.a"), &mut sw.a_weight);
                    f(b + 1, &format!("head.jam.l{l}.{st}.b"), &mut sw.b_weight);
                }
            }
        }
    }
    fn visit_scalars(&mut self, mut f: impl FnMut(u32, &str, &mut f32)) {
        let cv = &mut self.jam_predictor.jev_head.compute_value;
        f(7016, "head.cv.b_val", &mut cv.b_value);
        f(7018, "head.cv.b_comp", &mut cv.b_completion);
        f(7020, "head.cv.b_gain", &mut cv.b_gain);
        f(7022, "head.cv.b_unc", &mut cv.b_uncertainty);
        let bg = &mut self.jam_predictor.adapters.bridge.gate;
        f(7037, "head.bridge.gate", bg);
    }
    #[must_use]
    pub fn all_head_params(&self) -> Vec<(ParamId, String, VF)> {
        let (mut c, mut p) = (self.clone(), Vec::new());
        c.visit_vecs(|id, n, v| p.push((ParamId(id), n.into(), v.clone())));
        c.visit_scalars(|id, n, v| p.push((ParamId(id), n.into(), vec![*v])));
        p
    }
    pub fn sync_from_fp32(&mut self, m: &BTreeMap<ParamId, VF>) {
        self.visit_vecs(|id, _, dst| {
            if let Some(v) = m.get(&ParamId(id)) {
                dst.clone_from(v);
            }
        });
        self.visit_scalars(|id, _, dst| {
            if let Some(v) = m.get(&ParamId(id)) {
                *dst = v[0];
            }
        });
    }
}

pub(crate) fn push_f32_grad(map: &mut BTreeMap<ParamId, V>, id: ParamId, g: &[f32]) {
    let slot = map.entry(id).or_insert_with(|| vec![0.0; g.len()]);
    for (d, &x) in slot.iter_mut().zip(g) {
        *d += f64::from(x);
    }
}
pub(crate) fn accumulate_jam_lora_grads(map: &mut BTreeMap<ParamId, V>, lg: &JamLoraGradients) {
    for (&(l, ref s), (da, db)) in &lg.sites {
        if let Some(b) = jam_lora_pid_base(l, s) {
            push_f32_grad(map, ParamId(b), da);
            push_f32_grad(map, ParamId(b + 1), db);
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PostCommitTargetStateEncoder {
    pub hidden_dim: usize,
    pub latent_dim: usize,
    pub proj: VF,
    pub bias: VF,
    pub warmup_steps: u64,
    pub ema_decay: Option<f32>,
    pub last_param_version: u64,
}
impl PostCommitTargetStateEncoder {
    pub fn new(h: usize, d: usize, p: VF, b: VF, wu: u64, ema: Option<f32>, v: u64) -> Res<Self> {
        req! { h > 0 && d > 0 && p.len() == d * h && b.len() == d, InvalidLayout, "target enc shape" }
        req! { !ema.is_some_and(|t| !t.is_finite() || !(0.0..1.0).contains(&t)), Config, "ema_decay" }
        Ok(Self {
            hidden_dim: h,
            latent_dim: d,
            proj: p,
            bias: b,
            warmup_steps: wu,
            ema_decay: ema,
            last_param_version: v,
        })
    }
    pub fn encode_stop_grad(&self, h_next: &[f32]) -> Res<VF> {
        let h = self.hidden_dim;
        req! { h_next.len() == h && h_next.iter().all(|v| v.is_finite()), InvalidLayout, "invalid h_next" }
        let hn = f32_to_f64(h_next);
        let mut out = Vec::with_capacity(self.latent_dim);
        for r in 0..self.latent_dim {
            let row = f32_to_f64(&self.proj[r * h..(r + 1) * h]);
            out.push((f64::from(self.bias[r]) + dot_f64(&row, &hn)) as f32);
        }
        Ok(out)
    }
    pub fn update_post_commit(&mut self, st: u64, nv: u64, op: &[f32], ob: &[f32]) -> Res<bool> {
        req! { nv > self.last_param_version, ArtifactVerify, "EMA refuses stale param_version" }
        req! { op.len() == self.proj.len() && ob.len() == self.bias.len(), InvalidLayout, "online state_proj shape" }
        self.last_param_version = nv;
        let Some(tau) = self.ema_decay.filter(|_| st > self.warmup_steps) else {
            return Ok(false);
        };
        let (t64, om) = (f64::from(tau), 1.0 - f64::from(tau));
        let p0 = self.proj.iter_mut().zip(op);
        for (dst, &src) in p0.chain(self.bias.iter_mut().zip(ob)) {
            *dst = (t64 * f64::from(*dst) + om * f64::from(src)) as f32;
        }
        Ok(true)
    }
}

#[derive(Clone, Debug)]
pub struct SuccessorEvalRecord {
    pub z_t: VF,
    pub z_next_target: VF,
    pub pred_true_action: VF,
    pub pred_shuffled_action: VF,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SuccessorCollapseAuditReport {
    pub mean_latent_variance: f64,
    pub min_dim_std: f64,
    pub centered_gram_effective_rank: f64,
    pub true_mse: f64,
    pub constant_baseline_mse_ratio: f64,
    pub copy_state_mse_ratio: f64,
    pub action_shuffle_mse_margin: f64,
    pub passed: bool,
}
fn jacobi_eigs(mut a: V, d: usize) -> V {
    for _ in 0..(d * d * 12).max(32) {
        let (mut p, mut q, mut mx) = (0, 1, 0.0_f64);
        for r in 0..d {
            for c in (r + 1)..d {
                if a[r * d + c].abs() > mx {
                    (mx, p, q) = (a[r * d + c].abs(), r, c);
                }
            }
        }
        if mx < 1e-12 {
            break;
        }
        let (app, aqq, apq) = (a[p * d + p], a[q * d + q], a[p * d + q]);
        let tau = (aqq - app) / (2.0 * apq);
        let t = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
        let (c, s) = (1.0 / (1.0 + t * t).sqrt(), t / (1.0 + t * t).sqrt());
        (a[p * d + p], a[q * d + q], a[p * d + q], a[q * d + p]) =
            (app - t * apq, aqq + t * apq, 0.0, 0.0);
        for k in (0..d).filter(|&k| k != p && k != q) {
            let (akp, akq) = (a[k * d + p], a[k * d + q]);
            (a[k * d + p], a[p * d + k]) = (c * akp - s * akq, c * akp - s * akq);
            (a[k * d + q], a[q * d + k]) = (s * akp + c * akq, s * akp + c * akq);
        }
    }
    (0..d).map(|i| a[i * d + i].max(0.0)).collect()
}
pub fn audit_successor_representation(
    records: &[SuccessorEvalRecord],
    min_std: f64,
    min_erank: f64,
) -> Res<SuccessorCollapseAuditReport> {
    req! { records.len() >= 4 && records[0].z_next_target.len() >= 2, Config, "successor audit size" }
    let (n, d) = (records.len(), records[0].z_next_target.len());
    let ok = |s: &[f32]| s.len() == d && s.iter().all(|v| v.is_finite());
    for r in records {
        req! { ok(&r.z_t) && ok(&r.z_next_target) && ok(&r.pred_true_action) && ok(&r.pred_shuffled_action), InvalidLayout, "SuccessorEvalRecord" }
    }
    let (in_f, ind) = (1.0 / (n as f64), 1.0 / ((n * d) as f64));
    let mut mz = vec![0.0_f64; d];
    for r in records {
        for j in 0..d {
            mz[j] += f64::from(r.z_next_target[j]) * in_f;
        }
    }
    let (mut vz, mut cov, mut mt, mut mc, mut mcp, mut ms) =
        (vec![0.0; d], vec![0.0; d * d], 0.0, 0.0, 0.0, 0.0);
    for r in records {
        let zn = f32_to_f64(&r.z_next_target);
        let zc: V = (0..d).map(|j| zn[j] - mz[j]).collect();
        for j in 0..d {
            vz[j] += zc[j] * zc[j] * in_f;
            for k in 0..d {
                cov[j * d + k] += zc[j] * zc[k] * in_f;
            }
            mt += (f64::from(r.pred_true_action[j]) - zn[j]).powi(2) * ind;
            mc += zc[j] * zc[j] * ind;
            mcp += (f64::from(r.z_t[j]) - zn[j]).powi(2) * ind;
            ms += (f64::from(r.pred_shuffled_action[j]) - zn[j]).powi(2) * ind;
        }
    }
    let mvar = vz.iter().sum::<f64>() / (d as f64);
    let smin = vz.iter().map(|v| v.sqrt()).fold(f64::INFINITY, f64::min);
    let eigs = jacobi_eigs(cov, d);
    let (es, mut ent) = (eigs.iter().sum::<f64>(), 0.0_f64);
    for &l in &eigs {
        if es > 1e-15 && l / es > 1e-15 {
            ent -= (l / es) * (l / es).ln();
        }
    }
    let erank = if es <= 1e-15 { 0.0 } else { ent.exp() };
    let (cr, cpr, sm) = (mt / mc.max(1e-15), mt / mcp.max(1e-15), ms - mt);
    let passed = smin >= min_std && erank >= min_erank && cr < 1.0 && cpr < 1.0 && sm > 0.0;
    req! { passed, ArtifactVerify, "C05: successor representation collapsed" }
    Ok(SuccessorCollapseAuditReport {
        mean_latent_variance: mvar,
        min_dim_std: smin,
        centered_gram_effective_rank: erank,
        true_mse: mt,
        constant_baseline_mse_ratio: cr,
        copy_state_mse_ratio: cpr,
        action_shuffle_mse_margin: sm,
        passed,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    type FdP = (usize, f64, f64);
    struct FdCtx<'a, M, E>(&'a M, &'a GM, E);
    impl<M: Clone, E: Fn(&M) -> f64> FdCtx<'_, M, E> {
        fn c(&self, id: ParamId, ix: &[usize], s: fn(&mut M) -> &mut [f64]) -> Vec<FdP> {
            let g = &self.1.grads[&id];
            let mut p = Vec::with_capacity(ix.len());
            for &i in ix {
                let (mut a, mut b) = (self.0.clone(), self.0.clone());
                let w = s(&mut a)[i];
                let h = central_fd_step(w);
                (s(&mut a)[i], s(&mut b)[i]) = (w + h, w - h);
                p.push((i, g[i], ((self.2)(&a) - (self.2)(&b)) / (2.0 * h)));
            }
            verify_analytic_vs_numeric_slice(id, BpttNumericPrecision::Fp64, &p).unwrap();
            p
        }
    }
    #[test]
    fn n2_fp64_and_fp32_dense_7proj_rmsnorm_dgamma_scatter_add_sharded_lse_and_quant_view() {
        let cfg = DenseMicroGraphConfig::spec_default();
        let m0 = DenseTransformerMicroGraph::new_seeded(cfg.clone(), 42, true).unwrap();
        let pat = [5_u32, 11, 5, 23, 42, 11, 5, 99];
        let mut x = Vec::with_capacity(32);
        let mut y = Vec::with_capacity(32);
        for i in 0..32 {
            let tk = pat[i % 8] + ((i / 16) as u32) * 3;
            x.push(tk);
            y.push((i % 3 != 0).then_some((((tk as usize) + 7) % 256, 1.25)));
        }
        let (l3, _, g3) = m0.forward_backward(&x, 2, 16, &y, None, true).unwrap();
        let mut m1 = m0.clone();
        m1.cfg.vocab_shards = 1;
        let (l1, _, g1) = m1.forward_backward(&x, 2, 16, &y, None, true).unwrap();
        assert!((l3 - l1).abs() < 1e-13);
        for (&id, v3) in &g3.grads {
            for (&a, &b) in v3.iter().zip(&g1.grads[&id]) {
                assert!((a - b).abs() < 1e-13);
            }
        }
        type DM = DenseTransformerMicroGraph;
        let ev = |m: &DM| m.forward_backward(&x, 2, 16, &y, None, true).unwrap().0;
        let (ctx, eid) = (FdCtx(&m0, &g3, ev), m0.embed_param_id);
        let ep = ctx.c(eid, &[320, 333, 357], |m| &mut m.embed_tokens);
        let mut fp32 = Vec::with_capacity(ep.len());
        for &(i, a, n) in &ep {
            fp32.push((i, f64::from(a as f32), n));
        }
        verify_analytic_vs_numeric_slice(eid, BpttNumericPrecision::Fp32, &fp32).unwrap();
        fn base_mut(p: &mut Lin) -> &mut [f64] {
            match p.base {
                LinearBaseStorage::FullPrecision(ref mut w, _) => w,
                LinearBaseStorage::FrozenQuantizedView(_) => &mut [],
            }
        }
        let wid = m0.layers[1].mlp.projs[2].weight_param_id.unwrap();
        ctx.c(wid, &[0, 129, 777], |m| {
            base_mut(&mut m.layers[1].mlp.projs[2])
        });
        let nid = m0.layers[1].norms[0].id;
        ctx.c(nid, &[0, 19, 48], |m| &mut m.layers[1].norms[0].gamma);
        let mut bad = cfg;
        bad.compute_rmsnorm_d_gamma = false;
        assert!(DenseTransformerMicroGraph::new_seeded(bad, 42, true).is_err());
        let mut qm = m0;
        let qc: Vec<i8> = (0..4096).map(|i| ((i % 15) as i8) - 7).collect();
        qm.layers[2].attn[0].base =
            LinearBaseStorage::new_frozen_quantized(qc, vec![0.04; 128], 32, 4).unwrap();
        qm.layers[2].attn[0].weight_param_id = None;
        let mut ft = qm.clone();
        if let LinearBaseStorage::FrozenQuantizedView(ref mut q) = ft.layers[2].attn[0].base {
            q.declared_trainable = true;
        }
        assert!(ft.forward_backward(&x, 2, 16, &y, None, true).is_err());
        let mut ext = Conf::new(2, 16, 64);
        let crd = TapSiteKind::EpiloguePostMixNorm.coord(0, 12, 1, 0);
        ext.inject(crd, &vec![0.25; 64]).unwrap();
        let ny = vec![None; 32];
        let r0 = qm.forward_backward(&x, 2, 16, &ny, Some(&ext), true);
        let (_, _, qg) = r0.unwrap();
        let l0 = qm.layers[0].attn[0].weight_param_id.unwrap();
        assert!(qg.grads[&l0].iter().any(|&g| g.abs() > 1e-6));
    }
    #[test]
    fn n2_inkling2_looped_3pass_swa_shortconv_moe_shared_lora_matches_fd() {
        type IM = Inkling2LoopedMicroGraph;
        fn la(p: &mut Lin) -> &mut [f64] {
            &mut p.lora.as_mut().unwrap().a
        }
        fn lb(p: &mut Lin) -> &mut [f64] {
            &mut p.lora.as_mut().unwrap().b
        }
        let sb = InklingTrainingPathKind::SimplifiedControlBaselineOnly;
        assert!(sb.validate_for_native_joint().is_err());
        let id2 = [1.0, 0.0, 0.0, 1.0];
        let ctl = run_simplified_wq_tanh_wo_control_baseline_only(&[0.5, -0.25], &id2, &id2, 2);
        assert_eq!(ctl.unwrap().len(), 2);
        let m0 = IM::new_seeded_shared_lora(
            Inkling2LoopedBpttConfig::micro_default(),
            1234,
            &[0, 1, 2, 3],
        )
        .unwrap();
        let x: Vec<u32> = (0..32).map(|i| ((i * 17 + 3) % 256) as u32).collect();
        let y: Vec<_> = (0..32).map(|i| Some(((i * 13 + 9) % 256, 1.0))).collect();
        let r0 = m0.forward_and_optional_backward(&x, 2, 16, &y, None, true, true);
        let (l0, t0, g0) = r0.unwrap();
        assert!(l0 > 0.0 && t0.min_topk_boundary_margin > 1e-3);
        let ev = |m: &IM| {
            m.forward_and_optional_backward(&x, 2, 16, &y, None, false, true)
                .unwrap()
                .0
        };
        let ctx = FdCtx(&m0, &g0, ev);
        let qid = m0.core_attn[0].lora.as_ref().unwrap().param_id_a;
        ctx.c(qid, &[0, 17, 99], |m| la(&mut m.core_attn[0]));
        let eid = m0.core_experts[0].projs[2]
            .lora
            .as_ref()
            .unwrap()
            .param_id_b;
        ctx.c(eid, &[0, 33, 127], |m| lb(&mut m.core_experts[0].projs[2]));
        ctx.c(m0.loop_gate_param_id, &[0, 31, 77], |m| {
            &mut m.loop_gate_logits
        });
    }
}
