//! `SurgeryMap`, multi-round source-ID composition, and pre-selection masked
//! routing (`softmax_first`, `sigmoid_bias`, and DeepSeek-V4.1 dual-bias
//! `sqrtsoftplus`) with canonical ascending original source-ID tie-breaking
//! (`A2.05`, `DS.1`, `Q16`, `Q68`).

use std::collections::BTreeSet;
use tensvode_core_error::{CoreError, CoreResult};

/// Deterministic tie-breaking policy across equal router scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TieBreakPolicy {
    /// Break ties strictly by ascending original parent expert ID.
    OriginalIdAsc,
}

/// Complete bijective expert and channel surgery mapping for one MoE layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurgeryMap {
    pub layer: usize,
    pub e_original: usize,
    pub k: usize,
    /// Map from physical slot `0..e_retained` to original source expert ID.
    pub new_to_old: Vec<usize>,
    /// Bijective inverse map from original source expert ID `0..e_original` to physical slot.
    pub old_to_new: Vec<Option<usize>>,
    /// Protected original source expert IDs that MUST be retained.
    pub protected: Vec<usize>,
    /// Optional per-retained-slot kept channel index lists (aligned with `new_to_old`).
    pub channel_maps: Vec<Vec<usize>>,
    pub tie_break: TieBreakPolicy,
    pub shared_preserved: bool,
    pub layout_in: String,
    pub layout_out: String,
}

impl SurgeryMap {
    /// Constructs and validates a `SurgeryMap` from `new_to_old`, automatically building
    /// its exact bijective `old_to_new` inverse.
    #[allow(clippy::too_many_arguments)]
    pub fn from_new_to_old(
        layer: usize,
        e_original: usize,
        k: usize,
        new_to_old: Vec<usize>,
        protected: Vec<usize>,
        channel_maps: Vec<Vec<usize>>,
        shared_preserved: bool,
        layout_in: impl Into<String>,
        layout_out: impl Into<String>,
    ) -> CoreResult<Self> {
        let mut old_to_new = vec![None; e_original];
        for (slot, &old_id) in new_to_old.iter().enumerate() {
            if old_id >= e_original {
                return Err(CoreError::Config("SurgeryMap new_to_old ID out of range"));
            }
            if old_to_new[old_id].is_some() {
                return Err(CoreError::Config("SurgeryMap duplicate ID in new_to_old"));
            }
            old_to_new[old_id] = Some(slot);
        }
        let map = Self {
            layer,
            e_original,
            k,
            new_to_old,
            old_to_new,
            protected,
            channel_maps,
            tie_break: TieBreakPolicy::OriginalIdAsc,
            shared_preserved,
            layout_in: layout_in.into(),
            layout_out: layout_out.into(),
        };
        map.validate()?;
        Ok(map)
    }

    /// Strictly validates bijectivity, range bounds, protection completeness, and channel maps.
    pub fn validate(&self) -> CoreResult<()> {
        if self.e_original == 0
            || self.k == 0
            || self.new_to_old.is_empty()
            || self.k > self.new_to_old.len()
            || self.new_to_old.len() > self.e_original
        {
            return Err(CoreError::Config(
                "SurgeryMap requires 1 <= k <= retained <= e_original",
            ));
        }
        if self.old_to_new.len() != self.e_original {
            return Err(CoreError::Config(
                "SurgeryMap old_to_new length mismatch with e_original",
            ));
        }
        if self.layout_in.trim().is_empty() || self.layout_out.trim().is_empty() {
            return Err(CoreError::Config(
                "SurgeryMap requires non-empty layout_in and layout_out tags",
            ));
        }

        let mut seen = vec![false; self.e_original];
        for (slot, &old_id) in self.new_to_old.iter().enumerate() {
            if old_id >= self.e_original {
                return Err(CoreError::Config("SurgeryMap new_to_old ID out of range"));
            }
            if seen[old_id] {
                return Err(CoreError::Config("SurgeryMap duplicate ID in new_to_old"));
            }
            seen[old_id] = true;
            if self.old_to_new[old_id] != Some(slot) {
                return Err(CoreError::Config(
                    "SurgeryMap old_to_new is not the bijective inverse of new_to_old",
                ));
            }
        }
        let some_count = self.old_to_new.iter().filter(|x| x.is_some()).count();
        if some_count != self.new_to_old.len() {
            return Err(CoreError::Config(
                "SurgeryMap old_to_new contains extra non-bijective entries",
            ));
        }

        let mut seen_prot = BTreeSet::new();
        for &pid in &self.protected {
            if pid >= self.e_original {
                return Err(CoreError::Config(
                    "SurgeryMap protected expert ID out of range",
                ));
            }
            if !seen_prot.insert(pid) {
                return Err(CoreError::Config(
                    "SurgeryMap duplicate protected expert ID",
                ));
            }
            if self.old_to_new[pid].is_none() {
                return Err(CoreError::Config(
                    "SurgeryMap dropped a protected expert ID",
                ));
            }
        }

        if !self.channel_maps.is_empty() {
            if self.channel_maps.len() != self.new_to_old.len() {
                return Err(CoreError::InvalidLayout(
                    "SurgeryMap channel_maps length must match new_to_old length",
                ));
            }
            for chs in &self.channel_maps {
                if chs.is_empty() {
                    return Err(CoreError::InvalidLayout(
                        "SurgeryMap channel map entry cannot be empty",
                    ));
                }
                let mut ch_seen = BTreeSet::new();
                for &c in chs {
                    if !ch_seen.insert(c) {
                        return Err(CoreError::InvalidLayout(
                            "SurgeryMap channel map contains duplicate channel index",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Composes `self` (parent -> intermediate) with `child` (intermediate -> final)
    /// so repeated pruning always preserves true original parent expert IDs.
    ///
    /// Example: `self.new_to_old = [0, 2, 4, 7]` composed with `child.new_to_old = [1, 3]`
    /// yields `new_to_old = [2, 7]` over `e_original = 8`, never exposing `[1, 3]` as parent IDs.
    pub fn compose(&self, child: &Self) -> CoreResult<Self> {
        self.validate()?;
        child.validate()?;
        if self.layer != child.layer {
            return Err(CoreError::Config(
                "SurgeryMap::compose layer index mismatch",
            ));
        }
        if child.e_original != self.new_to_old.len() {
            return Err(CoreError::Config(
                "SurgeryMap::compose child.e_original must match parent retained count",
            ));
        }
        if self.layout_out != child.layout_in {
            return Err(CoreError::InvalidLayout(
                "SurgeryMap::compose layout_out != child.layout_in",
            ));
        }

        let mut composed_new_to_old = Vec::with_capacity(child.new_to_old.len());
        for &inter_slot in &child.new_to_old {
            composed_new_to_old.push(self.new_to_old[inter_slot]);
        }

        // Preserve every parent protected ID (rejecting if child dropped one) plus child protected IDs.
        let mut composed_protected = BTreeSet::new();
        for &parent_prot in &self.protected {
            let inter_slot = self.old_to_new[parent_prot].ok_or(CoreError::Config(
                "parent protected ID missing from intermediate map",
            ))?;
            if child.old_to_new[inter_slot].is_none() {
                return Err(CoreError::Config(
                    "SurgeryMap::compose child dropped an upstream protected expert",
                ));
            }
            composed_protected.insert(parent_prot);
        }
        for &child_prot_slot in &child.protected {
            composed_protected.insert(self.new_to_old[child_prot_slot]);
        }

        // Compose per-expert channel maps when present.
        let composed_channels = if self.channel_maps.is_empty() && child.channel_maps.is_empty() {
            Vec::new()
        } else if self.channel_maps.is_empty() {
            child.channel_maps.clone()
        } else if child.channel_maps.is_empty() {
            child
                .new_to_old
                .iter()
                .map(|&inter_slot| self.channel_maps[inter_slot].clone())
                .collect()
        } else {
            let mut out_chs = Vec::with_capacity(child.new_to_old.len());
            for (c_slot, &inter_slot) in child.new_to_old.iter().enumerate() {
                let parent_chs = &self.channel_maps[inter_slot];
                let mut composed = Vec::with_capacity(child.channel_maps[c_slot].len());
                for &ch_idx in &child.channel_maps[c_slot] {
                    let orig_ch = *parent_chs.get(ch_idx).ok_or(CoreError::InvalidLayout(
                        "SurgeryMap::compose child channel index out of parent channel range",
                    ))?;
                    composed.push(orig_ch);
                }
                out_chs.push(composed);
            }
            out_chs
        };

        Self::from_new_to_old(
            self.layer,
            self.e_original,
            child.k,
            composed_new_to_old,
            composed_protected.into_iter().collect(),
            composed_channels,
            self.shared_preserved && child.shared_preserved,
            self.layout_in.clone(),
            child.layout_out.clone(),
        )
    }

    /// Number of retained physical experts.
    #[must_use]
    pub fn retained_count(&self) -> usize {
        self.new_to_old.len()
    }
}

/// Pre-selection masked softmax-first routing over full parent logits (`len == surgery.e_original`).
///
/// Eliminated experts are masked to `-inf` BEFORE top-k selection, ties are broken strictly by
/// ascending original source ID, and surviving selected weights are renormalized to sum to `1.0`.
/// Returns `(original_source_id, weight)` pairs in selection order.
pub fn route_masked_softmax_first(
    full_logits: &[f32],
    surgery: &SurgeryMap,
) -> CoreResult<Vec<(usize, f32)>> {
    surgery.validate()?;
    if full_logits.len() != surgery.e_original {
        return Err(CoreError::InvalidLayout(
            "route_masked_softmax_first logits length mismatch with e_original",
        ));
    }

    // Mask eliminated experts to -inf BEFORE selection; retain surviving (orig_id, logit).
    let mut surviving: Vec<(usize, f32)> = Vec::with_capacity(surgery.new_to_old.len());
    for (orig_id, &raw_logit) in full_logits.iter().enumerate() {
        if surgery.old_to_new[orig_id].is_some() {
            if !raw_logit.is_finite() {
                return Err(CoreError::NumericalFault(
                    "non-finite logit on surviving expert",
                ));
            }
            surviving.push((orig_id, raw_logit));
        } else {
            let _masked = f32::NEG_INFINITY;
        }
    }

    softmax_first_canonical(&surviving, surgery.k)
}

/// Physical compact softmax-first routing over pruned logits (`len == surgery.retained_count()`).
/// Produces bit-for-bit identical `(original_source_id, weight)` output as
/// [`route_masked_softmax_first`] regardless of physical slot permutation (e.g., `[3,2,1,0]`).
pub fn route_physical_softmax_first(
    compact_logits: &[f32],
    surgery: &SurgeryMap,
) -> CoreResult<Vec<(usize, f32)>> {
    surgery.validate()?;
    if compact_logits.len() != surgery.new_to_old.len() {
        return Err(CoreError::InvalidLayout(
            "route_physical_softmax_first logits length mismatch with retained count",
        ));
    }
    let mut surviving: Vec<(usize, f32)> = Vec::with_capacity(compact_logits.len());
    for (slot, &logit) in compact_logits.iter().enumerate() {
        if !logit.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite logit in compact router output",
            ));
        }
        surviving.push((surgery.new_to_old[slot], logit));
    }
    // Canonicalize order by ascending original ID so summation order is permutation-invariant.
    surviving.sort_unstable_by_key(|&(orig_id, _)| orig_id);
    softmax_first_canonical(&surviving, surgery.k)
}

fn softmax_first_canonical(
    surviving_asc: &[(usize, f32)],
    k: usize,
) -> CoreResult<Vec<(usize, f32)>> {
    if surviving_asc.len() < k || k == 0 {
        return Err(CoreError::Config(
            "surviving expert count smaller than top-k",
        ));
    }
    let max_logit = surviving_asc
        .iter()
        .map(|&(_, v)| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);

    // Step 1: Softmax over surviving experts in canonical ascending original-ID order.
    let mut probs: Vec<(usize, f64, f32)> = Vec::with_capacity(surviving_asc.len());
    let mut total_exp = 0.0_f64;
    for &(orig_id, logit) in surviving_asc {
        let e = (f64::from(logit) - max_logit).exp();
        total_exp += e;
        probs.push((orig_id, e, logit));
    }
    if !total_exp.is_finite() || total_exp <= 0.0 {
        return Err(CoreError::NumericalFault(
            "invalid softmax denominator in route_masked_softmax_first",
        ));
    }
    for item in &mut probs {
        item.1 /= total_exp;
    }

    // Step 2: Top-k by probability descending, breaking ties strictly by ascending original ID.
    probs.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    probs.truncate(k);

    // Step 3: Renormalize selected probabilities to sum to 1.0.
    let top_sum: f64 = probs.iter().map(|p| p.1).sum();
    if !top_sum.is_finite() || top_sum <= 0.0 {
        return Err(CoreError::NumericalFault(
            "zero selected probability mass in route_masked_softmax_first",
        ));
    }
    let out: Vec<(usize, f32)> = probs
        .into_iter()
        .map(|(orig_id, p, _)| (orig_id, (p / top_sum) as f32))
        .collect();
    Ok(out)
}

/// Pre-selection masked sigmoid + correction-bias routing (Nemotron / Comet / DeepSeek style).
///
/// 1. Eliminated experts are masked to `-inf` BEFORE top-k selection.
/// 2. Surviving experts compute unbiased `raw = sigmoid(logit)` and selection score
///    `sel = raw + correction_bias`.
/// 3. Top-k surviving experts are selected by `sel` descending, breaking ties strictly by
///    ascending original source ID.
/// 4. Unbiased `raw` scores of the selected experts are renormalized and multiplied by `scale`.
pub fn route_masked_sigmoid_bias(
    full_logits: &[f32],
    correction_bias: &[f32],
    scale: f32,
    surgery: &SurgeryMap,
) -> CoreResult<Vec<(usize, f32)>> {
    surgery.validate()?;
    if full_logits.len() != surgery.e_original || correction_bias.len() != surgery.e_original {
        return Err(CoreError::InvalidLayout(
            "route_masked_sigmoid_bias logits or bias length mismatch with e_original",
        ));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(CoreError::Config(
            "route_masked_sigmoid_bias requires finite positive scale",
        ));
    }

    let mut surviving: Vec<(usize, f32, f32)> = Vec::with_capacity(surgery.new_to_old.len());
    for orig_id in 0..surgery.e_original {
        if surgery.old_to_new[orig_id].is_some() {
            let l = full_logits[orig_id];
            let b = correction_bias[orig_id];
            if !l.is_finite() || !b.is_finite() {
                return Err(CoreError::NumericalFault(
                    "non-finite logit or bias on surviving expert",
                ));
            }
            surviving.push((orig_id, l, b));
        } else {
            let _masked = f32::NEG_INFINITY;
        }
    }
    sigmoid_bias_canonical(&surviving, scale, surgery.k)
}

/// Physical compact sigmoid + correction-bias routing matching [`route_masked_sigmoid_bias`]
/// bit-for-bit regardless of physical slot permutation.
pub fn route_physical_sigmoid_bias(
    compact_logits: &[f32],
    compact_bias: &[f32],
    scale: f32,
    surgery: &SurgeryMap,
) -> CoreResult<Vec<(usize, f32)>> {
    surgery.validate()?;
    if compact_logits.len() != surgery.new_to_old.len()
        || compact_bias.len() != surgery.new_to_old.len()
    {
        return Err(CoreError::InvalidLayout(
            "route_physical_sigmoid_bias compact length mismatch with retained count",
        ));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(CoreError::Config(
            "route_physical_sigmoid_bias requires finite positive scale",
        ));
    }
    let mut surviving: Vec<(usize, f32, f32)> = Vec::with_capacity(compact_logits.len());
    for slot in 0..compact_logits.len() {
        let l = compact_logits[slot];
        let b = compact_bias[slot];
        if !l.is_finite() || !b.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite compact logit or bias",
            ));
        }
        surviving.push((surgery.new_to_old[slot], l, b));
    }
    surviving.sort_unstable_by_key(|&(orig_id, _, _)| orig_id);
    sigmoid_bias_canonical(&surviving, scale, surgery.k)
}

fn sigmoid_bias_canonical(
    surviving_asc: &[(usize, f32, f32)],
    scale: f32,
    k: usize,
) -> CoreResult<Vec<(usize, f32)>> {
    if surviving_asc.len() < k || k == 0 {
        return Err(CoreError::Config(
            "surviving expert count smaller than top-k",
        ));
    }
    let mut scored: Vec<(usize, f64, f64)> = Vec::with_capacity(surviving_asc.len());
    for &(orig_id, logit, bias) in surviving_asc {
        let raw = 1.0_f64 / (1.0_f64 + (-f64::from(logit)).exp());
        let sel = raw + f64::from(bias);
        scored.push((orig_id, sel, raw));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(k);

    let raw_sum: f64 = scored.iter().map(|s| s.2).sum();
    if !raw_sum.is_finite() || raw_sum <= 0.0 {
        return Err(CoreError::NumericalFault(
            "zero unbiased sigmoid mass in route_masked_sigmoid_bias",
        ));
    }
    let scale_f64 = f64::from(scale);
    Ok(scored
        .into_iter()
        .map(|(orig_id, _, raw)| (orig_id, ((raw / raw_sum) * scale_f64) as f32))
        .collect())
}

/// Default unbiased routing weight scale for DeepSeek-V4.1 `sqrtsoftplus` routing (`DS.3`).
pub const DS41_SQRT_SOFTPLUS_DEFAULT_SCALE: f32 = 1.5;

/// Stabilization epsilon added to unbiased score denominator in DeepSeek-V4.1 `sqrtsoftplus` routing.
pub const DS41_SQRT_SOFTPLUS_EPS: f64 = 1e-20;

/// Pre-selection masked DeepSeek-V4.1 dual-bias `sqrtsoftplus` routing over full parent logits
/// (`len == surgery.e_original`) (`DS.1`, `DS.3`, `Q16`, `Q68`).
///
/// 1. Computes FP32 `z = logit / gate_temp` and overflow-safe `s_e = sqrt(softplus(z))`
///    where `softplus(z) = z.max(0.0) + (-z.abs()).exp().ln_1p()`.
/// 2. Selects `b_e = bias_vl[orig_id]` when `image_mask` is `true` (requiring `bias_vl.is_some()`),
///    otherwise `bias[orig_id]`.
/// 3. Masks eliminated experts to `-inf` BEFORE top-k selection, sorts surviving experts by
///    `s_e + b_e` descending with strict ascending `orig_id` tie-breaking, and takes `top_k = surgery.k`.
/// 4. Computes unbiased weights `w_i = scale * s_{e_i} / (sum(s_{e_j}) + 1e-20)` (default `scale = 1.5`),
///    NEVER including `b_e` in numerator or denominator.
#[allow(clippy::too_many_arguments)]
pub fn route_masked_sqrtsoftplus_bias(
    full_logits: &[f32],
    bias: &[f32],
    bias_vl: Option<&[f32]>,
    image_mask: bool,
    gate_temp: f32,
    scale: f32,
    surgery: &SurgeryMap,
) -> CoreResult<Vec<(usize, f32)>> {
    surgery.validate()?;
    if full_logits.len() != surgery.e_original || bias.len() != surgery.e_original {
        return Err(CoreError::InvalidLayout(
            "route_masked_sqrtsoftplus_bias logits or bias length mismatch with e_original",
        ));
    }
    if let Some(bvl) = bias_vl
        && bvl.len() != surgery.e_original
    {
        return Err(CoreError::InvalidLayout(
            "route_masked_sqrtsoftplus_bias bias_vl length mismatch with e_original",
        ));
    }
    if !gate_temp.is_finite() || gate_temp <= 0.0 {
        return Err(CoreError::Config(
            "route_masked_sqrtsoftplus_bias requires finite positive gate_temp",
        ));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(CoreError::Config(
            "route_masked_sqrtsoftplus_bias requires finite positive scale",
        ));
    }
    let active_bias = if image_mask {
        bias_vl.ok_or(CoreError::Config(
            "route_masked_sqrtsoftplus_bias requires bias_vl when image_mask is true",
        ))?
    } else {
        bias
    };

    let mut surviving: Vec<(usize, f32, f32)> = Vec::with_capacity(surgery.new_to_old.len());
    for orig_id in 0..surgery.e_original {
        if surgery.old_to_new[orig_id].is_some() {
            let l = full_logits[orig_id];
            let b = active_bias[orig_id];
            if !l.is_finite() || !b.is_finite() {
                return Err(CoreError::NumericalFault(
                    "non-finite logit or bias on surviving expert in route_masked_sqrtsoftplus_bias",
                ));
            }
            surviving.push((orig_id, l, b));
        } else {
            let _masked = f32::NEG_INFINITY;
        }
    }
    sqrtsoftplus_bias_canonical(&surviving, gate_temp, scale, surgery.k)
}

/// Physical compact DeepSeek-V4.1 dual-bias `sqrtsoftplus` routing over retained logits
/// (`len == surgery.retained_count()`), guaranteed bit-for-bit identical to
/// [`route_masked_sqrtsoftplus_bias`] regardless of physical slot permutation (`DS.1`, `Q16`, `Q68`).
#[allow(clippy::too_many_arguments)]
pub fn route_physical_sqrtsoftplus_bias(
    compact_logits: &[f32],
    compact_bias: &[f32],
    compact_bias_vl: Option<&[f32]>,
    image_mask: bool,
    gate_temp: f32,
    scale: f32,
    surgery: &SurgeryMap,
) -> CoreResult<Vec<(usize, f32)>> {
    surgery.validate()?;
    let retained = surgery.new_to_old.len();
    if compact_logits.len() != retained || compact_bias.len() != retained {
        return Err(CoreError::InvalidLayout(
            "route_physical_sqrtsoftplus_bias compact length mismatch with retained count",
        ));
    }
    if let Some(bvl) = compact_bias_vl
        && bvl.len() != retained
    {
        return Err(CoreError::InvalidLayout(
            "route_physical_sqrtsoftplus_bias compact bias_vl length mismatch with retained count",
        ));
    }
    if !gate_temp.is_finite() || gate_temp <= 0.0 {
        return Err(CoreError::Config(
            "route_physical_sqrtsoftplus_bias requires finite positive gate_temp",
        ));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(CoreError::Config(
            "route_physical_sqrtsoftplus_bias requires finite positive scale",
        ));
    }
    let active_bias = if image_mask {
        compact_bias_vl.ok_or(CoreError::Config(
            "route_physical_sqrtsoftplus_bias requires compact_bias_vl when image_mask is true",
        ))?
    } else {
        compact_bias
    };

    let mut surviving: Vec<(usize, f32, f32)> = Vec::with_capacity(retained);
    for slot in 0..retained {
        let l = compact_logits[slot];
        let b = active_bias[slot];
        if !l.is_finite() || !b.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite compact logit or bias in route_physical_sqrtsoftplus_bias",
            ));
        }
        surviving.push((surgery.new_to_old[slot], l, b));
    }
    surviving.sort_unstable_by_key(|&(orig_id, _, _)| orig_id);
    sqrtsoftplus_bias_canonical(&surviving, gate_temp, scale, surgery.k)
}

fn sqrtsoftplus_bias_canonical(
    surviving_asc: &[(usize, f32, f32)],
    gate_temp: f32,
    scale: f32,
    k: usize,
) -> CoreResult<Vec<(usize, f32)>> {
    if surviving_asc.len() < k || k == 0 {
        return Err(CoreError::Config(
            "surviving expert count smaller than top-k",
        ));
    }
    let mut scored: Vec<(usize, f64, f64)> = Vec::with_capacity(surviving_asc.len());
    for &(orig_id, logit, bias) in surviving_asc {
        let z = logit / gate_temp;
        if !z.is_finite() {
            return Err(CoreError::NumericalFault(
                "scaled logit (logit / gate_temp) overflowed FP32",
            ));
        }
        let z64 = f64::from(z);
        let softplus = z64.max(0.0_f64) + (-z64.abs()).exp().ln_1p();
        let s_e = softplus.max(0.0_f64).sqrt();
        let sel = s_e + f64::from(bias);
        if !s_e.is_finite() || !sel.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite sqrtsoftplus score or selection value",
            ));
        }
        scored.push((orig_id, sel, s_e));
    }

    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(k);

    let s_sum: f64 = scored.iter().map(|item| item.2).sum();
    let denom = s_sum + DS41_SQRT_SOFTPLUS_EPS;
    if !denom.is_finite() || denom <= 0.0 {
        return Err(CoreError::NumericalFault(
            "invalid unbiased sqrtsoftplus denominator",
        ));
    }
    let scale_f64 = f64::from(scale);
    Ok(scored
        .into_iter()
        .map(|(orig_id, _, s_e)| (orig_id, ((scale_f64 * s_e) / denom) as f32))
        .collect())
}

/// Validates that a candidate routing result matches pre-selection masking and rejects
/// illegal post-top-k removal (where eliminated experts were dropped after top-k selection).
pub fn verify_pre_selection_route_contract(
    full_logits: &[f32],
    candidate_routes: &[(usize, f32)],
    surgery: &SurgeryMap,
    tol: f32,
) -> CoreResult<()> {
    let reference = route_masked_softmax_first(full_logits, surgery)?;
    if candidate_routes.len() != reference.len() {
        return Err(CoreError::InvalidLayout(
            "post-top-k pruning detected: candidate route count != k",
        ));
    }
    for (cand, ref_item) in candidate_routes.iter().zip(reference.iter()) {
        if cand.0 != ref_item.0 || (cand.1 - ref_item.1).abs() > tol {
            return Err(CoreError::InvalidLayout(
                "routing mismatch against pre-selection masked reference",
            ));
        }
    }
    Ok(())
}

/// Simulates illegal post-top-k pruning (select top-k over full logits, then drop eliminated IDs)
/// purely for negative contract detection and regression testing.
#[must_use]
pub fn simulate_illegal_post_topk_pruning(
    full_logits: &[f32],
    surgery: &SurgeryMap,
) -> Vec<(usize, f32)> {
    let mut pairs: Vec<(usize, f32)> = full_logits.iter().copied().enumerate().collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.truncate(surgery.k);
    let kept: Vec<(usize, f32)> = pairs
        .into_iter()
        .filter(|&(id, _)| surgery.old_to_new.get(id).copied().flatten().is_some())
        .collect();
    if kept.is_empty() {
        return Vec::new();
    }
    let max_v = kept[0].1;
    let sum: f32 = kept.iter().map(|(_, v)| (v - max_v).exp()).sum();
    kept.into_iter()
        .map(|(id, v)| (id, (v - max_v).exp() / sum))
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn t_a2_05_pos() {
        // 1. Full-retain reversed permutation [3, 2, 1, 0] matches unmasked reference identically
        //    including ties broken strictly by ascending original source ID.
        let full_id = SurgeryMap::from_new_to_old(
            0,
            4,
            2,
            vec![0, 1, 2, 3],
            vec![0],
            Vec::new(),
            true,
            "gguf_q4_0_split_v1",
            "gguf_q4_0_split_v1",
        )
        .unwrap();
        let full_rev = SurgeryMap::from_new_to_old(
            0,
            4,
            2,
            vec![3, 2, 1, 0],
            vec![0],
            Vec::new(),
            true,
            "gguf_q4_0_split_v1",
            "gguf_q4_0_split_v1",
        )
        .unwrap();

        // Logits with exact 3-way tie across IDs 0, 2, 3 and lower ID 1.
        let logits4 = [1.5_f32, 0.2, 1.5, 1.5];
        let rev_logits4 = [1.5_f32, 1.5, 0.2, 1.5]; // physical slots map to [3, 2, 1, 0]
        let ref_route = route_masked_softmax_first(&logits4, &full_id).unwrap();
        let rev_route = route_physical_softmax_first(&rev_logits4, &full_rev).unwrap();
        assert_eq!(ref_route, rev_route);
        assert_eq!(ref_route[0].0, 0);
        assert_eq!(ref_route[1].0, 2);

        // 2. Non-contiguous subset [0, 2, 4, 7] over E=8, k=2 matches pre-selection masked reference.
        let round1 = SurgeryMap::from_new_to_old(
            0,
            8,
            2,
            vec![0, 2, 4, 7],
            vec![2],
            Vec::new(),
            true,
            "gguf_q4_0_split_v1",
            "gguf_q4_0_split_v1",
        )
        .unwrap();
        // Eliminated expert 1 has the highest logit (9.0); pre-selection mask must ignore it.
        let logits8 = [1.2_f32, 9.0, 2.5, 8.0, 2.5, 7.0, 6.0, 3.0];
        let compact4 = [1.2_f32, 2.5, 2.5, 3.0];
        let masked_r1 = route_masked_softmax_first(&logits8, &round1).unwrap();
        let phys_r1 = route_physical_softmax_first(&compact4, &round1).unwrap();
        assert_eq!(masked_r1, phys_r1);
        assert_eq!(masked_r1[0].0, 7);
        assert_eq!(masked_r1[1].0, 2); // tie between 2 and 4 broken by ascending source ID!
        verify_pre_selection_route_contract(&logits8, &phys_r1, &round1, 0.0).unwrap();

        // Also test sigmoid + correction bias routing parity (Comet scale = 5.0).
        let bias8 = [0.0_f32, 1.0, 0.4, 0.9, 0.4, 0.5, 0.2, 0.1];
        let compact_bias4 = [0.0_f32, 0.4, 0.4, 0.1];
        let sig_masked = route_masked_sigmoid_bias(&logits8, &bias8, 5.0, &round1).unwrap();
        let sig_phys =
            route_physical_sigmoid_bias(&compact4, &compact_bias4, 5.0, &round1).unwrap();
        assert_eq!(sig_masked, sig_phys);
        let weight_sum: f32 = sig_phys.iter().map(|(_, w)| *w).sum();
        assert!((weight_sum - 5.0).abs() < 1e-5);

        // 3. Multi-round composition: [0, 2, 4, 7] followed by child slots [1, 3] -> original [2, 7]!
        let round2 = SurgeryMap::from_new_to_old(
            0,
            4,
            2,
            vec![1, 3],
            vec![1], // intermediate slot 1 == original ID 2
            Vec::new(),
            true,
            "gguf_q4_0_split_v1",
            "gguf_q4_0_split_v1",
        )
        .unwrap();
        let composed = round1.compose(&round2).unwrap();
        assert_eq!(composed.e_original, 8);
        assert_eq!(composed.new_to_old, vec![2, 7]);
        assert_eq!(
            composed.old_to_new,
            vec![None, None, Some(0), None, None, None, None, Some(1)]
        );
        assert_eq!(composed.protected, vec![2]);

        let compact2 = [2.5_f32, 3.0];
        let masked_r2 = route_masked_softmax_first(&logits8, &composed).unwrap();
        let phys_r2 = route_physical_softmax_first(&compact2, &composed).unwrap();
        assert_eq!(masked_r2, phys_r2);
        assert_eq!(phys_r2[0].0, 7);
        assert_eq!(phys_r2[1].0, 2);
    }

    #[test]
    fn t_a2_05_neg() {
        let round1 = SurgeryMap::from_new_to_old(
            0,
            8,
            2,
            vec![0, 2, 4, 7],
            vec![2],
            Vec::new(),
            true,
            "gguf_q4_0_split_v1",
            "gguf_q4_0_split_v1",
        )
        .unwrap();

        // Post-top-k removal mismatch MUST be detected and rejected.
        let logits8 = [1.2_f32, 9.0, 2.5, 8.0, 2.5, 7.0, 6.0, 3.0];
        let illegal_post = simulate_illegal_post_topk_pruning(&logits8, &round1);
        assert!(illegal_post.is_empty()); // Both top-2 (1, 3) were eliminated!
        assert!(
            verify_pre_selection_route_contract(&logits8, &illegal_post, &round1, 1e-6).is_err()
        );

        // Duplicate IDs rejected.
        assert!(
            SurgeryMap::from_new_to_old(
                0,
                8,
                2,
                vec![0, 2, 2, 7],
                vec![2],
                Vec::new(),
                true,
                "a",
                "a"
            )
            .is_err()
        );
        // Out-of-range ID rejected.
        assert!(
            SurgeryMap::from_new_to_old(
                0,
                8,
                2,
                vec![0, 2, 4, 8],
                vec![2],
                Vec::new(),
                true,
                "a",
                "a"
            )
            .is_err()
        );
        // Missing protected ID rejected.
        assert!(
            SurgeryMap::from_new_to_old(
                0,
                8,
                2,
                vec![0, 4, 7],
                vec![2],
                Vec::new(),
                true,
                "a",
                "a"
            )
            .is_err()
        );
        // Non-bijective old_to_new rejected.
        let mut corrupt = round1.clone();
        corrupt.old_to_new[1] = Some(0);
        assert!(corrupt.validate().is_err());

        // Composition that drops upstream protected expert (#2 == slot 1) MUST be rejected.
        let drops_prot = SurgeryMap::from_new_to_old(
            0,
            4,
            2,
            vec![0, 3], // keeps original [0, 7], dropping #2!
            Vec::new(),
            Vec::new(),
            true,
            "gguf_q4_0_split_v1",
            "gguf_q4_0_split_v1",
        )
        .unwrap();
        assert!(round1.compose(&drops_prot).is_err());
    }

    #[test]
    fn t_q68_surgery_pos() {
        // Surviving subset [0, 2, 4, 7] over E=8, k=2; eliminated #1/#3 have huge logits & biases.
        let map_asc = SurgeryMap::from_new_to_old(
            14,
            8,
            2,
            vec![0, 2, 4, 7],
            vec![2],
            Vec::new(),
            true,
            "ds41_fp8_v1",
            "ds41_fp8_v1",
        )
        .unwrap();
        // Permuted physical slot ordering [7, 4, 2, 0] MUST produce bit-identical output!
        let map_perm = SurgeryMap::from_new_to_old(
            14,
            8,
            2,
            vec![7, 4, 2, 0],
            vec![2],
            Vec::new(),
            true,
            "ds41_fp8_v1",
            "ds41_fp8_v1",
        )
        .unwrap();

        let full_logits = [0.6_f32, 99.0, 2.0, 88.0, 1.4, 50.0, 40.0, 1.8];
        // Text bias boosts #0 strongly (+5.0) so #0 beats #4 and #7 in selection!
        let bias_text = [5.0_f32, 99.0, 0.1, 99.0, 0.0, 0.0, 0.0, 0.0];
        // Slightly larger bias on #0 (+8.0) keeps the same selected pair (#0, #2):
        // weights MUST remain bit-for-bit identical because bias NEVER enters weights!
        let bias_text_shifted = [8.0_f32, 99.0, 0.1, 99.0, 0.0, 0.0, 0.0, 0.0];
        // Vision bias promotes #4 (+6.0) and #7 (+4.0) instead of #0/#2 when image_mask=true.
        let bias_vl = [0.0_f32, 99.0, 0.0, 99.0, 6.0, 0.0, 0.0, 4.0];

        let gate_temp = 2.0_f32;
        let scale = DS41_SQRT_SOFTPLUS_DEFAULT_SCALE;

        let r_text = route_masked_sqrtsoftplus_bias(
            &full_logits,
            &bias_text,
            Some(&bias_vl),
            false,
            gate_temp,
            scale,
            &map_asc,
        )
        .unwrap();
        let r_text_shifted = route_masked_sqrtsoftplus_bias(
            &full_logits,
            &bias_text_shifted,
            Some(&bias_vl),
            false,
            gate_temp,
            scale,
            &map_asc,
        )
        .unwrap();
        assert_eq!(r_text[0].0, 0);
        assert_eq!(r_text[1].0, 2);
        // Bias flipped selection to (#0, #2), and shifting bias did not change weights by a single bit!
        assert_eq!(r_text.len(), r_text_shifted.len());
        for (a, b) in r_text.iter().zip(r_text_shifted.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.to_bits(), b.1.to_bits());
        }
        // Verify exact DS.3 unbiased weight formula and sum == 1.5.
        let sp = |l: f32| -> f64 {
            let z = f64::from(l / gate_temp);
            (z.max(0.0) + (-z.abs()).exp().ln_1p()).sqrt()
        };
        let s0 = sp(full_logits[0]);
        let s2 = sp(full_logits[2]);
        let exp_w0 = (1.5_f64 * s0 / (s0 + s2 + DS41_SQRT_SOFTPLUS_EPS)) as f32;
        let exp_w2 = (1.5_f64 * s2 / (s0 + s2 + DS41_SQRT_SOFTPLUS_EPS)) as f32;
        assert_eq!(r_text[0].1.to_bits(), exp_w0.to_bits());
        assert_eq!(r_text[1].1.to_bits(), exp_w2.to_bits());
        assert!(((r_text[0].1 + r_text[1].1) - 1.5).abs() < 1e-6);

        // Switching image_mask=true uses bias_vl and selects (#4, #7).
        let r_vl = route_masked_sqrtsoftplus_bias(
            &full_logits,
            &bias_text,
            Some(&bias_vl),
            true,
            gate_temp,
            scale,
            &map_asc,
        )
        .unwrap();
        assert_eq!(r_vl[0].0, 4);
        assert_eq!(r_vl[1].0, 7);

        // Permuted physical slots [7, 4, 2, 0] produce bit-for-bit identical output for both text and VL!
        let perm_logits = [
            full_logits[7],
            full_logits[4],
            full_logits[2],
            full_logits[0],
        ];
        let perm_bias = [bias_text[7], bias_text[4], bias_text[2], bias_text[0]];
        let perm_bias_vl = [bias_vl[7], bias_vl[4], bias_vl[2], bias_vl[0]];
        let r_phys_text = route_physical_sqrtsoftplus_bias(
            &perm_logits,
            &perm_bias,
            Some(&perm_bias_vl),
            false,
            gate_temp,
            scale,
            &map_perm,
        )
        .unwrap();
        let r_phys_vl = route_physical_sqrtsoftplus_bias(
            &perm_logits,
            &perm_bias,
            Some(&perm_bias_vl),
            true,
            gate_temp,
            scale,
            &map_perm,
        )
        .unwrap();
        for (a, b) in r_text.iter().zip(r_phys_text.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.to_bits(), b.1.to_bits());
        }
        for (a, b) in r_vl.iter().zip(r_phys_vl.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.to_bits(), b.1.to_bits());
        }

        // Exact tie broken strictly by ascending orig_id across reversed physical slots.
        let tie_logits = [1.0_f32; 8];
        let zero_bias = [0.0_f32; 8];
        let r_tie_masked = route_masked_sqrtsoftplus_bias(
            &tie_logits,
            &zero_bias,
            None,
            false,
            1.0,
            1.5,
            &map_asc,
        )
        .unwrap();
        let r_tie_phys = route_physical_sqrtsoftplus_bias(
            &[1.0_f32; 4],
            &[0.0_f32; 4],
            None,
            false,
            1.0,
            1.5,
            &map_perm,
        )
        .unwrap();
        assert_eq!(r_tie_masked, r_tie_phys);
        assert_eq!(r_tie_masked[0].0, 0);
        assert_eq!(r_tie_masked[1].0, 2);

        // Overflow-safe check on extreme positive/negative logits.
        let ext_logits = [1e20_f32, 0.0, -1e20_f32, 0.0, 1e18_f32, 0.0, 0.0, -1e18_f32];
        let r_ext = route_masked_sqrtsoftplus_bias(
            &ext_logits,
            &zero_bias,
            None,
            false,
            1.0,
            1.5,
            &map_asc,
        )
        .unwrap();
        assert!(r_ext.iter().all(|(_, w)| w.is_finite() && *w >= 0.0));
    }

    #[test]
    fn t_q68_surgery_neg() {
        let valid_map = SurgeryMap::from_new_to_old(
            14,
            8,
            2,
            vec![0, 2, 4, 7],
            vec![2],
            Vec::new(),
            true,
            "ds41_fp8_v1",
            "ds41_fp8_v1",
        )
        .unwrap();
        let logits8 = [0.5_f32; 8];
        let bias8 = [0.1_f32; 8];

        // 1. Surviving < k rejected (both via tampered SurgeryMap and direct canonical guard).
        let mut too_few = valid_map.clone();
        too_few.k = 5;
        assert!(
            route_masked_sqrtsoftplus_bias(&logits8, &bias8, None, false, 1.0, 1.5, &too_few)
                .is_err()
        );
        assert!(
            route_physical_sqrtsoftplus_bias(
                &[0.5_f32; 4],
                &[0.1_f32; 4],
                None,
                false,
                1.0,
                1.5,
                &too_few
            )
            .is_err()
        );
        assert!(sqrtsoftplus_bias_canonical(&[(0, 1.0, 0.0)], 1.0, 1.5, 2).is_err());

        // 2. image_mask=true with bias_vl=None rejected on both masked and physical paths.
        assert!(
            route_masked_sqrtsoftplus_bias(&logits8, &bias8, None, true, 1.0, 1.5, &valid_map)
                .is_err()
        );
        assert!(
            route_physical_sqrtsoftplus_bias(
                &[0.5_f32; 4],
                &[0.1_f32; 4],
                None,
                true,
                1.0,
                1.5,
                &valid_map
            )
            .is_err()
        );

        // 3. Invalid gate_temp / scale / non-finite values / length mismatches rejected.
        assert!(
            route_masked_sqrtsoftplus_bias(&logits8, &bias8, None, false, 0.0, 1.5, &valid_map)
                .is_err()
        );
        assert!(
            route_masked_sqrtsoftplus_bias(&logits8, &bias8, None, false, -1.0, 1.5, &valid_map)
                .is_err()
        );
        assert!(
            route_masked_sqrtsoftplus_bias(&logits8, &bias8, None, false, 1.0, 0.0, &valid_map)
                .is_err()
        );
        let mut nan_logits = logits8;
        nan_logits[2] = f32::NAN;
        assert!(
            route_masked_sqrtsoftplus_bias(&nan_logits, &bias8, None, false, 1.0, 1.5, &valid_map)
                .is_err()
        );
        let mut inf_bias = bias8;
        inf_bias[4] = f32::INFINITY;
        assert!(
            route_masked_sqrtsoftplus_bias(&logits8, &inf_bias, None, false, 1.0, 1.5, &valid_map)
                .is_err()
        );
        assert!(
            route_masked_sqrtsoftplus_bias(
                &logits8,
                &bias8,
                Some(&[0.0_f32; 3]),
                true,
                1.0,
                1.5,
                &valid_map
            )
            .is_err()
        );
    }
}
