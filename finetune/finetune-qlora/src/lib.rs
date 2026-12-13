//! `tensvode-finetune-qlora` — 4-bit NormalFloat (`NF4`) double-quantized frozen base matrix
//! with on-the-fly dequantized forward & input-activation backward into FP32 LoRA adapters.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_finetune_lora::{LoraBackwardGrads, LoraBranch, lora_forward_and_backward};

pub const NF4_CODEBOOK: [f32; 16] = [
    -1.0,
    -0.6961928,
    -0.52507305,
    -0.3949175,
    -0.28444138,
    -0.18477343,
    -0.09105004,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.33791524,
    0.44070983,
    0.562617,
    0.72295684,
    1.0,
];

#[must_use]
pub fn dequantize_nf4_nibble(nibble: u8, absmax: f32) -> f32 {
    NF4_CODEBOOK[(nibble & 0x0F) as usize] * absmax
}

#[must_use]
pub fn nearest_nf4_nibble(normalized: f32) -> u8 {
    let mut best_idx = 0_u8;
    let mut best_err = f32::INFINITY;
    for (idx, &code) in NF4_CODEBOOK.iter().enumerate() {
        let err = (normalized - code).abs();
        if err < best_err {
            best_err = err;
            best_idx = idx as u8;
        }
    }
    best_idx
}

/// Double-quantized NF4 frozen base matrix (`[in_features, out_features]`):
/// - Weights packed 2 nibbles/byte across blocks of `block_size` (default 64).
/// - Per-block `absmax` scales double-quantized to `u8` relative to a single FP32 `super_scale`!
#[derive(Clone, Debug, PartialEq)]
pub struct FrozenNf4BaseMatrix {
    pub in_features: usize,
    pub out_features: usize,
    pub block_size: usize,
    pub packed_nibbles: Vec<u8>,
    pub quant_block_scales: Vec<u8>,
    pub super_scale: f32,
}

impl FrozenNf4BaseMatrix {
    pub fn quantize_from_f32(
        weights: &[f32],
        in_features: usize,
        out_features: usize,
        block_size: usize,
    ) -> CoreResult<Self> {
        let numel = in_features.saturating_mul(out_features);
        if numel == 0 || weights.len() != numel || block_size == 0 {
            return Err(CoreError::InvalidLayout(
                "FrozenNf4BaseMatrix::quantize_from_f32 shape mismatch",
            ));
        }
        let num_blocks = numel.div_ceil(block_size);
        let mut raw_scales = Vec::with_capacity(num_blocks);
        for start in (0..numel).step_by(block_size) {
            let end = (start + block_size).min(numel);
            let absmax = weights[start..end]
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f32, f32::max);
            raw_scales.push(absmax);
        }

        let max_scale = raw_scales.iter().copied().fold(0.0_f32, f32::max);
        let super_scale = if max_scale > 0.0 {
            max_scale / 255.0
        } else {
            1.0
        };
        let quant_block_scales: Vec<u8> = raw_scales
            .iter()
            .map(|&s| (s / super_scale).round().clamp(0.0, 255.0) as u8)
            .collect();

        let mut packed_nibbles = vec![0_u8; numel.div_ceil(2)];
        for (idx, &w_val) in weights.iter().enumerate() {
            let b_idx = idx / block_size;
            let eff_scale = f32::from(quant_block_scales[b_idx]) * super_scale;
            let nib = if eff_scale > 0.0 {
                nearest_nf4_nibble((w_val / eff_scale).clamp(-1.0, 1.0))
            } else {
                7
            };
            if idx % 2 == 0 {
                packed_nibbles[idx / 2] |= nib & 0x0F;
            } else {
                packed_nibbles[idx / 2] |= (nib & 0x0F) << 4;
            }
        }

        Ok(Self {
            in_features,
            out_features,
            block_size,
            packed_nibbles,
            quant_block_scales,
            super_scale,
        })
    }

    #[must_use]
    pub fn dequantize_to_f32(&self) -> Vec<f32> {
        let numel = self.in_features * self.out_features;
        let mut out = Vec::with_capacity(numel);
        for idx in 0..numel {
            let byte = self.packed_nibbles[idx / 2];
            let nib = if idx % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let absmax =
                f32::from(self.quant_block_scales[idx / self.block_size]) * self.super_scale;
            out.push(dequantize_nf4_nibble(nib, absmax));
        }
        out
    }

    #[must_use]
    pub fn compressed_bytes(&self) -> usize {
        self.packed_nibbles.len() + self.quant_block_scales.len() + 4
    }

    pub fn forward_and_backward_qlora(
        &self,
        x: &[f32],
        d_out: &[f32],
        rows: usize,
        lora_branch: &LoraBranch,
    ) -> CoreResult<(Vec<f32>, LoraBackwardGrads)> {
        let ephemeral_w = self.dequantize_to_f32();
        lora_forward_and_backward(
            x,
            &ephemeral_w,
            d_out,
            rows,
            self.in_features,
            self.out_features,
            lora_branch,
        )
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_finetune_core::LoraHyperparams;
    use tensvode_finetune_lora::init_zero_b_lora_branch;

    #[test]
    fn double_quant_nf4_achieves_7x_compression_and_propagates_input_gradients_into_lower_layers() {
        let (in_f, out_f) = (32_usize, 16_usize);
        let fp32_w: Vec<f32> = (0..(in_f * out_f))
            .map(|i| (((i * 17) % 101) as f32 - 50.0) * 0.01)
            .collect();
        let nf4 = FrozenNf4BaseMatrix::quantize_from_f32(&fp32_w, in_f, out_f, 64).unwrap();
        assert!(nf4.compressed_bytes() * 7 < fp32_w.len() * 4);

        let cfg = LoraHyperparams {
            rank: 4,
            alpha: 8.0,
            dropout: 0.0,
            target_modules: vec!["up_proj".to_string()],
        };
        let br = init_zero_b_lora_branch("qlora-sec", in_f, out_f, &cfg);
        let x = vec![0.5_f32; in_f];
        let dout = vec![1.0_f32; out_f];
        let (_y, grads) = nf4.forward_and_backward_qlora(&x, &dout, 1, &br).unwrap();
        let dx_norm: f32 = grads.d_input.iter().map(|v| v * v).sum();
        assert!(dx_norm > 1e-3);
        let db_norm: f32 = grads.d_lora_b.iter().map(|v| v * v).sum();
        assert!(db_norm > 1e-3);
    }
}
