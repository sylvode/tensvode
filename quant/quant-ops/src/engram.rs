//! DeepSeek-V4.1 Engram vocabulary folding, frozen 48-prime bucket lookup with `DEAD=-1`
//! image barrier (`engram.lookup_ids.v1`), and 4-stream per-copy independent RMS signed-sqrt
//! gated injection (`engram.inject.v1`, `Q70`, `DS.5`).

use crate::ds_hc_engram::{DS41_HC_STREAMS, DS41_RMS_EPS, check_finite_slice, sigmoid_f64};
use crate::linear::{ActQuantMode, activation_quantize, linear_gemm_quant_act};
use crate::weights::QuantWeightMatrix;
use std::collections::BTreeMap;
use tensvode_core_dtype::{bf16_to_f32, f32_to_bf16};
use tensvode_quant_codec::ds_act_dequant_ue8m0;
use tensvode_quant_core::{CancelToken, CoreError, CoreResult, QuantErrorCode};

/// Frozen 64-bit odd hash multipliers for Engram Layer 1 (`DS.5`).
pub const DS41_ENGRAM_L1_MULTS: [i64; 4] = [
    76_632_096_046_245,
    4_839_876_093_313,
    35_959_672_319_349,
    73_987_337_458_391,
];
/// Frozen 64-bit odd hash multipliers for Engram Layer 14 (`DS.5`).
pub const DS41_ENGRAM_L14_MULTS: [i64; 4] = [
    67_716_810_739_261,
    51_510_806_800_915,
    30_921_347_202_721,
    82_619_226_485_591,
];
/// Starting search threshold for the 48 distinct Engram prime buckets.
pub const DS41_ENGRAM_PRIME_BASE: u64 = 16_000_000;
/// Exact total rows in Layer 1 Engram table (`sum` of first 24 primes `>= 16_000_000`).
pub const DS41_ENGRAM_L1_ROWS: u64 = 384_006_168;
/// Exact total rows in Layer 14 Engram table (`sum` of next 24 primes).
pub const DS41_ENGRAM_L14_ROWS: u64 = 384_016_682;
/// Sentinel value marking an image-span barrier in [`NgramHashState`].
pub const DS41_ENGRAM_DEAD: i64 = -1;
/// Number of Engram lookup columns per layer (`3` n-gram orders × `8` heads = `24`).
pub const DS41_ENGRAM_COLS: usize = 24;

fn is_prime_u64(n: u64) -> bool {
    if n < 2 || n.is_multiple_of(2) {
        return n == 2;
    }
    let mut d = 3_u64;
    while d * d <= n {
        if n.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// Deterministically generates the exact 48 distinct Engram primes starting from `16_000_000`
/// (`[layer1_primes; 24]`, `[layer14_primes; 24]`) whose sums are `[384_006_168, 384_016_682]`.
#[must_use]
pub fn ds41_engram_primes() -> [[u64; DS41_ENGRAM_COLS]; 2] {
    let mut out = [[0_u64; DS41_ENGRAM_COLS]; 2];
    let mut cur = DS41_ENGRAM_PRIME_BASE;
    for layer in &mut out {
        for slot in layer.iter_mut() {
            while !is_prime_u64(cur) {
                cur += 1;
            }
            *slot = cur;
            cur += 1;
        }
    }
    out
}

/// Computes per-layer bucket start prefix offsets for the 24 Engram prime buckets.
#[must_use]
pub fn ds41_engram_offsets(primes: &[[u64; DS41_ENGRAM_COLS]; 2]) -> [[u64; DS41_ENGRAM_COLS]; 2] {
    let mut offsets = [[0_u64; DS41_ENGRAM_COLS]; 2];
    for l in 0..2 {
        let mut acc = 0_u64;
        for c in 0..DS41_ENGRAM_COLS {
            offsets[l][c] = acc;
            acc += primes[l][c];
        }
    }
    offsets
}

fn is_combining_mark(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
    )
}

fn fold_compat_and_strip_accents(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if is_combining_mark(ch) {
            continue;
        }
        match ch {
            '\u{00A0}' | '\u{3000}' | '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}' => {
                out.push(' ');
            }
            '\u{FF01}'..='\u{FF5E}' => {
                if let Some(ascii) = char::from_u32((ch as u32) - 0xFEE0) {
                    out.push(ascii);
                }
            }
            '\u{FB00}' => out.push_str("ff"),
            '\u{FB01}' => out.push_str("fi"),
            '\u{FB02}' => out.push_str("fl"),
            '\u{FB03}' => out.push_str("ffi"),
            '\u{FB04}' => out.push_str("ffl"),
            '\u{00B2}' => out.push('2'),
            '\u{00B3}' => out.push('3'),
            '\u{00B9}' => out.push('1'),
            'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' => out.push('A'),
            'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => out.push('a'),
            'Ç' | 'Ć' | 'Ĉ' | 'Ċ' | 'Č' => out.push('C'),
            'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => out.push('c'),
            'È' | 'É' | 'Ê' | 'Ë' => out.push('E'),
            'è' | 'é' | 'ê' | 'ë' => out.push('e'),
            'Ì' | 'Í' | 'Î' | 'Ï' => out.push('I'),
            'ì' | 'í' | 'î' | 'ï' => out.push('i'),
            'Ñ' | 'Ń' | 'Ņ' | 'Ň' => out.push('N'),
            'ñ' | 'ń' | 'ņ' | 'ň' => out.push('n'),
            'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' => out.push('O'),
            'ò' | 'ó' | 'ô' | 'õ' | 'ö' => out.push('o'),
            'Ś' | 'Ŝ' | 'Ş' | 'Š' => out.push('S'),
            'ś' | 'ŝ' | 'ş' | 'š' => out.push('s'),
            'Ù' | 'Ú' | 'Û' | 'Ü' => out.push('U'),
            'ù' | 'ú' | 'û' | 'ü' => out.push('u'),
            'Ý' => out.push('Y'),
            'ý' | 'ÿ' => out.push('y'),
            'Ź' | 'Ż' | 'Ž' => out.push('Z'),
            'ź' | 'ż' | 'ž' => out.push('z'),
            other => out.push(other),
        }
    }
    out
}

/// Exact DeepSeek-V4.1 Engram vocabulary folding normalizer (`DS.5`, `Q70`):
///
/// - If `decoded` contains `U+FFFD` (partial UTF-8 byte token), returns `raw_token`.
/// - Otherwise applies compatibility folding + accent stripping + lowercase + whitespace
///   collapse `[ \t\r\n]+ -> " "` + single-space `^ $` sentinel `U+E000` preservation + trim +
///   restore `U+E000 -> " "`, falling back to `decoded` if empty.
#[must_use]
pub fn fold_engram_token_text(decoded: &str, raw_token: &str) -> String {
    if decoded.contains('\u{FFFD}') {
        return raw_token.to_string();
    }
    let stripped = fold_compat_and_strip_accents(decoded);
    let lowered = stripped.to_lowercase();

    let mut collapsed = String::with_capacity(lowered.len());
    let mut in_ws = false;
    for ch in lowered.chars() {
        if matches!(ch, ' ' | '\t' | '\r' | '\n') || ch.is_whitespace() {
            if !in_ws {
                collapsed.push(' ');
                in_ws = true;
            }
        } else {
            collapsed.push(ch);
            in_ws = false;
        }
    }

    let sentineled = if collapsed == " " {
        "\u{E000}".to_string()
    } else {
        collapsed
    };
    let trimmed = sentineled.trim();
    let restored = trimmed.replace('\u{E000}', " ");
    if restored.is_empty() {
        decoded.to_string()
    } else {
        restored
    }
}

/// Builds a compressed vocabulary map assigning sequential IDs `0..num_unique` in first-seen order.
#[must_use]
pub fn build_engram_vocab_map(entries: &[(&str, &str)]) -> (Vec<u32>, u32) {
    let mut table: BTreeMap<String, u32> = BTreeMap::new();
    let mut out = Vec::with_capacity(entries.len());
    for &(decoded, raw_token) in entries {
        let key = fold_engram_token_text(decoded, raw_token);
        let next_id = table.len() as u32;
        let id = *table.entry(key).or_insert(next_id);
        out.push(id);
    }
    (out, table.len() as u32)
}

/// Session-isolated rolling n-gram hash state with `DEAD = -1` image barrier (`DS.5`, `Q70`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramHashState {
    pub pad_id: i64,
    /// Rolling window of previous 3 positions: `[t-1, t-2, t-3]` (`pad_id` before BOS, `DEAD` on image).
    pub history: [i64; 3],
}

impl NgramHashState {
    /// Initializes a clean session state with pre-BOS history filled with compressed `pad_id`.
    #[must_use]
    pub const fn new(compressed_pad_id: u32) -> Self {
        let p = compressed_pad_id as i64;
        Self {
            pad_id: p,
            history: [p, p, p],
        }
    }

    /// Advances state by one position, stopping lookback immediately at any `DEAD = -1` barrier.
    pub fn step(&mut self, compressed_tok_id: u32, engram_mask: bool) -> [i64; 4] {
        if !engram_mask {
            self.history = [DS41_ENGRAM_DEAD, self.history[0], self.history[1]];
            return [self.pad_id; 4];
        }
        let cur = i64::from(compressed_tok_id);
        let mut window = [self.pad_id; 4];
        window[0] = cur;
        for s in 0..3 {
            let prev = self.history[s];
            if prev == DS41_ENGRAM_DEAD {
                break;
            }
            window[s + 1] = prev;
        }
        self.history = [cur, self.history[0], self.history[1]];
        window
    }
}

/// Output of `engram.lookup_ids.v1` containing 24 disjoint-bucket row IDs per layer per token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramLookupOutput {
    pub layer1_row_ids: Vec<[u64; DS41_ENGRAM_COLS]>,
    pub layer14_row_ids: Vec<[u64; DS41_ENGRAM_COLS]>,
}

/// Computes deterministic Layer 1 and Layer 14 Engram table row IDs (`engram.lookup_ids.v1`, `Q70`).
pub fn engram_lookup_ids(
    token_ids: &[u32],
    engram_mask: &[bool],
    compressed_vocab_map: &[u32],
    state: &mut NgramHashState,
    cancel: &CancelToken,
) -> CoreResult<EngramLookupOutput> {
    cancel.check("engram.lookup_ids.v1")?;
    if token_ids.len() != engram_mask.len() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "engram.lookup_ids.v1",
            format!(
                "token_ids len ({}) != engram_mask len ({})",
                token_ids.len(),
                engram_mask.len()
            ),
        ));
    }
    let primes = ds41_engram_primes();
    let offsets = ds41_engram_offsets(&primes);
    let mults = [DS41_ENGRAM_L1_MULTS, DS41_ENGRAM_L14_MULTS];

    let mut layer1_row_ids = Vec::with_capacity(token_ids.len());
    let mut layer14_row_ids = Vec::with_capacity(token_ids.len());

    for (pos, (&raw_id, &mask)) in token_ids.iter().zip(engram_mask.iter()).enumerate() {
        if pos.is_multiple_of(64) {
            cancel.check("engram.lookup_ids.v1")?;
        }
        let comp_id = if mask {
            let idx = raw_id as usize;
            if idx >= compressed_vocab_map.len() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "engram.lookup_ids.v1",
                    format!(
                        "token_id {raw_id} out of range for vocab len {}",
                        compressed_vocab_map.len()
                    ),
                ));
            }
            compressed_vocab_map[idx]
        } else {
            0
        };
        let window = state.step(comp_id, mask);

        let mut rows_pair = [[0_u64; DS41_ENGRAM_COLS]; 2];
        for l in 0..2 {
            let p0 = window[0].wrapping_mul(mults[l][0]);
            let p1 = window[1].wrapping_mul(mults[l][1]);
            let p2 = window[2].wrapping_mul(mults[l][2]);
            let p3 = window[3].wrapping_mul(mults[l][3]);
            let r1 = p0 ^ p1;
            let r2 = r1 ^ p2;
            let r3 = r2 ^ p3;
            let hashes = [r1, r2, r3];
            for (ord_idx, &h_val) in hashes.iter().enumerate() {
                for head in 0..8 {
                    let col = ord_idx * 8 + head;
                    let prime = primes[l][col];
                    let rem = (h_val.rem_euclid(prime as i64)) as u64;
                    rows_pair[l][col] = rem + offsets[l][col];
                }
            }
        }
        layer1_row_ids.push(rows_pair[0]);
        layer14_row_ids.push(rows_pair[1]);
    }

    Ok(EngramLookupOutput {
        layer1_row_ids,
        layer14_row_ids,
    })
}

/// Output telemetry of `engram.inject.v1` exposing per-token, per-copy gates `[g_0, g_1, g_2, g_3]`.
#[derive(Clone, Debug, PartialEq)]
pub struct EngramInjectOutput {
    pub gates: Vec<[f32; DS41_HC_STREAMS]>,
}

/// Dequantizes gathered `24 × row_dim` `FP8 + UE8M0` Engram rows, projects through resident
/// `engram.wkv` (with dynamic `act_quant(FP8, G=32, UE8M0)`), and applies per-copy independent
/// RMS-normalized signed-sqrt gating to 4 HC streams (`engram.inject.v1`, `Q70`, `DS.5`).
#[allow(clippy::too_many_arguments)]
pub fn engram_inject(
    gathered_fp8: &[u8],
    gathered_scales: &[u8],
    num_tokens: usize,
    row_dim: usize,
    wkv_weight: &QuantWeightMatrix,
    q_weight: &[f32],
    k_weight: &[f32],
    engram_mask: &[bool],
    h_streams: &mut [f32],
    cancel: &CancelToken,
) -> CoreResult<EngramInjectOutput> {
    cancel.check("engram.inject.v1")?;
    wkv_weight.validate()?;
    if num_tokens == 0 || row_dim == 0 || !row_dim.is_multiple_of(32) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "engram.inject.v1",
            format!("num_tokens must be >= 1 and row_dim ({row_dim}) a positive multiple of 32"),
        ));
    }
    let table_cols = DS41_ENGRAM_COLS * row_dim;
    let scales_per_row = row_dim / 32;
    let scales_per_tok = DS41_ENGRAM_COLS * scales_per_row;
    if gathered_fp8.len() != num_tokens * table_cols
        || gathered_scales.len() != num_tokens * scales_per_tok
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "engram.inject.v1",
            "gathered Engram FP8 or UE8M0 buffer length mismatch",
        ));
    }
    if wkv_weight.cols() != table_cols || !wkv_weight.rows().is_multiple_of(5) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "engram.inject.v1",
            format!(
                "resident wkv shape [{}, {}] incompatible with [5*D, {table_cols}]",
                wkv_weight.rows(),
                wkv_weight.cols()
            ),
        ));
    }
    let hidden_dim = wkv_weight.rows() / 5;
    if q_weight.len() != DS41_HC_STREAMS * hidden_dim
        || k_weight.len() != DS41_HC_STREAMS * hidden_dim
        || h_streams.len() != num_tokens * DS41_HC_STREAMS * hidden_dim
        || engram_mask.len() != num_tokens
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "engram.inject.v1",
            "engram q_weight, k_weight, h_streams, or mask shape mismatch",
        ));
    }
    check_finite_slice(q_weight, "engram.inject.v1")?;
    check_finite_slice(k_weight, "engram.inject.v1")?;
    check_finite_slice(h_streams, "engram.inject.v1")?;

    let mut table_bf16_f32 = vec![0.0_f32; num_tokens * table_cols];
    for tok in 0..num_tokens {
        cancel.check("engram.inject.v1")?;
        let fp8_tok = &gathered_fp8[tok * table_cols..(tok + 1) * table_cols];
        let sc_tok = &gathered_scales[tok * scales_per_tok..(tok + 1) * scales_per_tok];
        let dst_tok = &mut table_bf16_f32[tok * table_cols..(tok + 1) * table_cols];
        for (blk, &sb) in sc_tok.iter().enumerate() {
            let start = blk * 32;
            let vals = ds_act_dequant_ue8m0(sb, &fp8_tok[start..start + 32])?;
            for (o, v) in dst_tok[start..start + 32].iter_mut().zip(vals) {
                *o = bf16_to_f32(f32_to_bf16(v));
            }
        }
    }

    let act_q = activation_quantize(
        &table_bf16_f32,
        num_tokens,
        table_cols,
        ActQuantMode::Fp8E4M3G32Ue8m0,
        cancel,
    )?;
    let kv_proj = linear_gemm_quant_act(&act_q, wkv_weight, cancel)?;

    let inv_sqrt_d = (hidden_dim as f64).sqrt().recip();
    let mut gates = Vec::with_capacity(num_tokens);
    let proj_stride = 5 * hidden_dim;
    let h_tok_stride = DS41_HC_STREAMS * hidden_dim;

    for tok in 0..num_tokens {
        if !engram_mask[tok] {
            gates.push([0.0_f32; DS41_HC_STREAMS]);
            continue;
        }
        let proj_tok = &kv_proj[tok * proj_stride..(tok + 1) * proj_stride];
        let keys_tok = &proj_tok[0..4 * hidden_dim];
        let val_tok = &proj_tok[4 * hidden_dim..5 * hidden_dim];
        let h_tok = &mut h_streams[tok * h_tok_stride..(tok + 1) * h_tok_stride];

        let mut g_tok = [0.0_f32; DS41_HC_STREAMS];
        for (c, g_slot) in g_tok.iter_mut().enumerate() {
            let h_c = &mut h_tok[c * hidden_dim..(c + 1) * hidden_dim];
            let k_c = &keys_tok[c * hidden_dim..(c + 1) * hidden_dim];
            let qw_c = &q_weight[c * hidden_dim..(c + 1) * hidden_dim];
            let kw_c = &k_weight[c * hidden_dim..(c + 1) * hidden_dim];

            let mut sum_h2 = 0.0_f64;
            let mut sum_k2 = 0.0_f64;
            let mut dot = 0.0_f64;
            for d in 0..hidden_dim {
                let hv = f64::from(h_c[d]);
                let kv = f64::from(k_c[d]);
                sum_h2 += hv * hv;
                sum_k2 += kv * kv;
                dot += hv * f64::from(qw_c[d]) * f64::from(kw_c[d]) * kv;
            }
            let r_h = (sum_h2 / (hidden_dim as f64) + DS41_RMS_EPS).sqrt().recip();
            let r_k = (sum_k2 / (hidden_dim as f64) + DS41_RMS_EPS).sqrt().recip();
            let z = r_h * r_k * inv_sqrt_d * dot;
            let signed_sqrt = (z.abs().max(1e-6_f64)).sqrt().copysign(z);
            let g_c = sigmoid_f64(signed_sqrt) as f32;
            *g_slot = g_c;
            for d in 0..hidden_dim {
                h_c[d] += g_c * val_tok[d];
            }
        }
        gates.push(g_tok);
    }

    Ok(EngramInjectOutput { gates })
}
