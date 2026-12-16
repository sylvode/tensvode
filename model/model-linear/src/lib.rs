//! `tensvode-model-linear` — Dense linear layer, block-quantized linear layer, and dynamic
//! Multi-LoRA / DoRA side-branch superposition contract.

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_dtype::{QuantFormat, f16_to_f32};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

#[derive(Clone, Debug)]
pub struct LoraBranch {
    pub adapter_id: String,
    pub rank: usize,
    pub scaling: f32,
    pub lora_a: Vec<f32>, // [in_features, rank]
    pub lora_b: Vec<f32>, // [rank, out_features]
    /// Optional DoRA (Weight-Decomposed Low-Rank Adaptation) output column magnitude vector `[out_features]`.
    pub dora_magnitude: Option<Vec<f32>>,
}

impl LoraBranch {
    #[must_use]
    pub fn new(
        adapter_id: impl Into<String>,
        rank: usize,
        scaling: f32,
        lora_a: Vec<f32>,
        lora_b: Vec<f32>,
    ) -> Self {
        Self {
            adapter_id: adapter_id.into(),
            rank,
            scaling,
            lora_a,
            lora_b,
            dora_magnitude: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LinearLayer {
    pub weight: Vec<f32>, // [in_features, out_features]
    pub in_features: usize,
    pub out_features: usize,
}

impl LinearLayer {
    pub fn forward(
        &self,
        x: &[f32],
        rows: usize,
        lora: Option<&LoraBranch>,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        match lora {
            Some(br) => self.forward_adapter_stack(x, rows, std::slice::from_ref(br), backend, ctx),
            None => self.forward_adapter_stack(x, rows, &[], backend, ctx),
        }
    }

    /// Evaluates `x * W` plus an ordered stack of dynamic LoRA / DoRA adapters without mutating `self.weight`.
    pub fn forward_adapter_stack(
        &self,
        x: &[f32],
        rows: usize,
        adapters: &[LoraBranch],
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        if x.len() != rows.saturating_mul(self.in_features)
            || self.weight.len() != self.in_features.saturating_mul(self.out_features)
        {
            return Err(CoreError::InvalidLayout(
                "LinearLayer input or weight dimension mismatch",
            ));
        }
        let mut base = backend.matmul_f32(
            x,
            &self.weight,
            rows,
            self.in_features,
            self.out_features,
            ctx,
        )?;
        for br in adapters {
            if br.lora_a.len() != self.in_features.saturating_mul(br.rank)
                || br.lora_b.len() != br.rank.saturating_mul(self.out_features)
            {
                return Err(CoreError::InvalidLayout(
                    "LoRA branch A/B shape incompatible with LinearLayer",
                ));
            }
            let low = backend.matmul_f32(x, &br.lora_a, rows, self.in_features, br.rank, ctx)?;
            let delta =
                backend.matmul_f32(&low, &br.lora_b, rows, br.rank, self.out_features, ctx)?;
            for (dst, &d) in base.iter_mut().zip(delta.iter()) {
                *dst += br.scaling * d;
            }
            if let Some(mag) = &br.dora_magnitude {
                if mag.len() != self.out_features {
                    return Err(CoreError::InvalidLayout(
                        "DoRA magnitude vector length must equal out_features",
                    ));
                }
                for r in 0..rows {
                    for (c, &m_val) in mag.iter().enumerate() {
                        base[r * self.out_features + c] *= m_val;
                    }
                }
            }
        }
        Ok(base)
    }
}

/// Block-quantized `Q8_0` linear layer (`[out_features, in_features]` row-quantized storage) supporting LoRA overlay.
#[derive(Clone, Debug)]
pub struct QuantizedLinearLayer {
    pub format: QuantFormat,
    pub packed_weights: Vec<u8>,
    pub in_features: usize,
    pub out_features: usize,
}

impl QuantizedLinearLayer {
    pub fn forward_q8_0(
        &self,
        x: &[f32],
        rows: usize,
        adapters: &[LoraBranch],
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        if self.format != QuantFormat::Q80
            || self.in_features % 32 != 0
            || x.len() != rows.saturating_mul(self.in_features)
        {
            return Err(CoreError::InvalidLayout(
                "QuantizedLinearLayer::forward_q8_0 requires Q80 and multiple-of-32 in_features",
            ));
        }
        let blocks_per_out = self.in_features / 32;
        let blk_bytes = QuantFormat::Q80.bytes_per_block();
        if self.packed_weights.len() != self.out_features * blocks_per_out * blk_bytes {
            return Err(CoreError::InvalidLayout(
                "QuantizedLinearLayer Q80 buffer length mismatch",
            ));
        }
        let mut out = vec![0.0_f32; rows * self.out_features];
        for r in 0..rows {
            let x_row = &x[r * self.in_features..(r + 1) * self.in_features];
            for o in 0..self.out_features {
                let mut acc = 0.0_f64;
                for b in 0..blocks_per_out {
                    let off = (o * blocks_per_out + b) * blk_bytes;
                    let sc = f16_to_f32(u16::from_le_bytes([
                        self.packed_weights[off],
                        self.packed_weights[off + 1],
                    ]));
                    if !sc.is_finite() {
                        return Err(CoreError::quant(
                            QuantErrorCode::ScaleUnderflowOrNan,
                            "model-linear::forward_q8_0",
                            "non-finite FP16 scale in Q8_0 linear layer",
                        ));
                    }
                    let mut sub = 0.0_f64;
                    for i in 0..32 {
                        sub += f64::from(self.packed_weights[off + 2 + i] as i8)
                            * f64::from(x_row[b * 32 + i]);
                    }
                    acc += f64::from(sc) * sub;
                }
                out[r * self.out_features + o] = acc as f32;
            }
        }
        for br in adapters {
            let low = backend.matmul_f32(x, &br.lora_a, rows, self.in_features, br.rank, ctx)?;
            let delta =
                backend.matmul_f32(&low, &br.lora_b, rows, br.rank, self.out_features, ctx)?;
            for (dst, &d) in out.iter_mut().zip(delta.iter()) {
                *dst += br.scaling * d;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_device::{BackendKind, DeviceDescriptor};
    use tensvode_core_dtype::DType;
    use tensvode_core_types::{ByteSize, DeviceId};

    struct MiniBackend(DeviceDescriptor);
    impl ComputeBackend for MiniBackend {
        fn descriptor(&self) -> &DeviceDescriptor {
            &self.0
        }
        fn supports_op(&self, _: tensvode_backend_core::LogicalOpKind, _: DType, _: bool) -> bool {
            true
        }
        fn matmul_f32(
            &self,
            a: &[f32],
            b: &[f32],
            m: usize,
            k: usize,
            n: usize,
            _: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            let mut out = vec![0.0; m * n];
            for r in 0..m {
                for c in 0..n {
                    for p in 0..k {
                        out[r * n + c] += a[r * k + p] * b[p * n + c];
                    }
                }
            }
            Ok(out)
        }
        fn rmsnorm_f32(
            &self,
            x: &[f32],
            _: &[f32],
            _: f32,
            _: usize,
            _: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            Ok(x.to_vec())
        }
    }

    #[test]
    fn multi_lora_and_dora_stack_superposes_accurately() {
        let b = MiniBackend(DeviceDescriptor {
            id: DeviceId(0),
            generation: 1,
            kind: BackendKind::Cpu,
            name: "mini".to_string(),
            arch_tag: "scalar".to_string(),
            unified_memory: true,
            total_memory: ByteSize(1024),
            warp_or_simd_width: 1,
            supported_dtypes: vec![DType::FP32],
        });
        let lin = LinearLayer {
            weight: vec![1.0, 0.0, 0.0, 1.0],
            in_features: 2,
            out_features: 2,
        };
        let lora1 = LoraBranch::new("sec-sql", 1, 0.5, vec![1.0, 1.0], vec![2.0, 0.0]);
        let mut lora2 = LoraBranch::new("sec-xss", 1, 1.0, vec![1.0, 0.0], vec![0.0, 3.0]);
        lora2.dora_magnitude = Some(vec![1.0, 2.0]);

        let mut ctx = ExecutionContext::eager();
        let y = lin
            .forward_adapter_stack(&[2.0, 1.0], 1, &[lora1, lora2], &b, &mut ctx)
            .unwrap();
        // Base: [2, 1]; + lora1 (0.5 * (2+1) * [2, 0] = [3, 0]) -> [5, 1];
        // + lora2 (1.0 * 2 * [0, 3] = [0, 6]) -> [5, 7]; * dora [1, 2] -> [5, 14]
        assert_eq!(y, vec![5.0, 14.0]);
    }

    #[test]
    fn quantized_linear_q8_0_uses_standard_34b_fp16_scale_blocks() {
        let b = MiniBackend(DeviceDescriptor {
            id: DeviceId(0),
            generation: 1,
            kind: BackendKind::Cpu,
            name: "mini".to_string(),
            arch_tag: "scalar".to_string(),
            unified_memory: true,
            total_memory: ByteSize(1024),
            warp_or_simd_width: 1,
            supported_dtypes: vec![DType::FP32],
        });
        let mut packed = vec![0_u8; 34];
        packed[0..2].copy_from_slice(&tensvode_core_dtype::f32_to_f16(0.25_f32).to_le_bytes());
        packed[2..34].fill(2); // weight = 0.5 everywhere
        let layer = QuantizedLinearLayer {
            format: QuantFormat::Q80,
            packed_weights: packed,
            in_features: 32,
            out_features: 1,
        };
        let mut ctx = ExecutionContext::eager();
        let y = layer
            .forward_q8_0(&[1.0_f32; 32], 1, &[], &b, &mut ctx)
            .unwrap();
        assert!((y[0] - 16.0).abs() < 1e-5);
    }
}
