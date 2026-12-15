//! Host wrappers & RAII module for CUDA Mixed-Precision (FP16 / BF16) and 4-Bit Double-Quantized
//! NF4 QLoRA Training (`CudaTrainPrecision`, `CudaBaseMatrix`, `CudaTrainQloraExt`).

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::Arc;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx};

use crate::cuda_train_bwd::CudaTrainBackwardSession;
use crate::cuda_train_qlora_src::CUDA_TRAIN_QLORA_SM70_SOURCE;

/// Base-weight storage precision for GPU LoRA / QLoRA training.
/// All activations, gradients, LoRA `A/B`, and AdamW moments remain FP32 for numerical stability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaTrainPrecision {
    Fp32,
    Fp16,
    Bf16,
    Nf4,
}

impl CudaTrainPrecision {
    pub fn parse_str(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fp32" | "f32" => Ok(Self::Fp32),
            "fp16" | "f16" => Ok(Self::Fp16),
            "bf16" => Ok(Self::Bf16),
            "nf4" | "qlora" | "4bit" => Ok(Self::Nf4),
            _ => Err(CoreError::Config(
                "invalid --precision (expected fp32 | fp16 | bf16 | nf4)",
            )),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
            Self::Bf16 => "bf16",
            Self::Nf4 => "nf4",
        }
    }
}

/// Device-resident handle to a frozen base weight matrix `[in_features, out_features]`.
#[derive(Clone, Copy, Debug)]
pub enum CudaBaseMatrix {
    Fp32(u64),
    Fp16(u64),
    Bf16(u64),
    Nf4 {
        d_packed: u64,
        d_scales: u64,
        super_scale: f32,
        block_size: u32,
    },
}

/// Round-to-nearest-even FP32 -> IEEE-754 FP16 (`u16` bits).
#[must_use]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | u16::from(mant != 0);
    }
    let h_exp = exp - 112;
    if h_exp >= 31 {
        return sign | 0x7C00;
    }
    if h_exp <= 0 {
        if h_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - h_exp);
        return sign | (m as u16);
    }
    let rounded = mant + 0x0000_0FFF + ((mant >> 13) & 1);
    if rounded >= 0x0080_0000 {
        let next_exp = h_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((h_exp as u16) << 10) | ((rounded >> 13) as u16)
}

/// Round-to-nearest-even FP32 -> BF16 (`u16` bits).
#[must_use]
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// RAII CUDA module holding the 6 mixed-precision / NF4 QLoRA matmul kernels.
pub struct CudaTrainQloraExt {
    driver: Arc<DynamicCudaDriver>,
    primary_ctx: usize,
    module: usize,
    fn_nt_f16: usize,
    fn_nn_f16: usize,
    fn_nt_bf16: usize,
    fn_nn_bf16: usize,
    fn_nt_nf4: usize,
    fn_nn_nf4: usize,
}

impl CudaTrainQloraExt {
    pub fn new(sess: &CudaTrainBackwardSession) -> CoreResult<Self> {
        let driver = sess.driver_arc();
        let primary_ctx = sess.primary_ctx();
        let sm: SmVersion = sess.sm();
        driver.set_current_context(primary_ctx)?;
        let compiled = compile_cuda_source_to_ptx(
            CUDA_TRAIN_QLORA_SM70_SOURCE,
            "tv_cuda_train_qlora_sm70_v1",
            sm,
        )?;
        let module = driver.load_module(&compiled.ptx_nul)?;
        let resolve = || -> CoreResult<[usize; 6]> {
            Ok([
                driver.get_function(module, b"tv_cuda_matmul_nt_f16\0")?,
                driver.get_function(module, b"tv_cuda_matmul_nn_f16\0")?,
                driver.get_function(module, b"tv_cuda_matmul_nt_bf16\0")?,
                driver.get_function(module, b"tv_cuda_matmul_nn_bf16\0")?,
                driver.get_function(module, b"tv_cuda_matmul_nt_nf4\0")?,
                driver.get_function(module, b"tv_cuda_matmul_nn_nf4\0")?,
            ])
        };
        let fns = match resolve() {
            Ok(f) => f,
            Err(e) => {
                driver.unload_module(module);
                return Err(e);
            }
        };
        Ok(Self {
            driver,
            primary_ctx,
            module,
            fn_nt_f16: fns[0],
            fn_nn_f16: fns[1],
            fn_nt_bf16: fns[2],
            fn_nn_bf16: fns[3],
            fn_nt_nf4: fns[4],
            fn_nn_nf4: fns[5],
        })
    }

    /// Uploads a frozen base weight matrix `[in_features, out_features]` in FP32, FP16, or BF16.
    pub fn upload_dense_base_matrix(
        sess: &mut CudaTrainBackwardSession,
        weights_f32: &[f32],
        precision: CudaTrainPrecision,
    ) -> CoreResult<(CudaBaseMatrix, usize)> {
        match precision {
            CudaTrainPrecision::Fp32 => {
                let bytes = weights_f32.len() * 4;
                let d = sess.alloc_managed(bytes)?;
                sess.upload_f32(d, weights_f32)?;
                Ok((CudaBaseMatrix::Fp32(d), bytes))
            }
            CudaTrainPrecision::Fp16 => {
                let half: Vec<u16> = weights_f32.iter().copied().map(f32_to_f16_bits).collect();
                let bytes = half.len() * 2;
                let d = sess.alloc_managed(bytes)?;
                sess.upload_u16(d, &half)?;
                Ok((CudaBaseMatrix::Fp16(d), bytes))
            }
            CudaTrainPrecision::Bf16 => {
                let bf: Vec<u16> = weights_f32.iter().copied().map(f32_to_bf16_bits).collect();
                let bytes = bf.len() * 2;
                let d = sess.alloc_managed(bytes)?;
                sess.upload_u16(d, &bf)?;
                Ok((CudaBaseMatrix::Bf16(d), bytes))
            }
            CudaTrainPrecision::Nf4 => Err(CoreError::Config(
                "use upload_nf4_base_matrix for 4-bit NF4 storage",
            )),
        }
    }

    /// Uploads an already double-quantized 4-bit NF4 matrix (`packed_nibbles` + `quant_block_scales`)
    /// with ZERO FP32 base allocation in VRAM.
    pub fn upload_nf4_base_matrix(
        sess: &mut CudaTrainBackwardSession,
        packed_nibbles: &[u8],
        quant_block_scales: &[u8],
        super_scale: f32,
        block_size: usize,
    ) -> CoreResult<(CudaBaseMatrix, usize)> {
        let d_packed = sess.alloc_managed(packed_nibbles.len().max(4))?;
        sess.upload_u8(d_packed, packed_nibbles)?;
        let d_scales = sess.alloc_managed(quant_block_scales.len().max(4))?;
        sess.upload_u8(d_scales, quant_block_scales)?;
        let bytes = packed_nibbles.len() + quant_block_scales.len() + 4;
        Ok((
            CudaBaseMatrix::Nf4 {
                d_packed,
                d_scales,
                super_scale,
                block_size: block_size as u32,
            },
            bytes,
        ))
    }

    /// Forward: `Y[m, out_dim] = (accumulate ? Y : 0) + X[m, in_dim] @ W[in_dim, out_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_base_matmul_nn(
        &self,
        sess: &CudaTrainBackwardSession,
        d_x: u64,
        w: CudaBaseMatrix,
        d_bias_or_zero: u64,
        d_y: u64,
        m_rows: u32,
        in_dim: u32,
        out_dim: u32,
        accumulate: bool,
    ) -> CoreResult<()> {
        match w {
            CudaBaseMatrix::Fp32(d_w) => sess.launch_matmul_f32(
                d_x,
                d_w,
                d_bias_or_zero,
                d_y,
                m_rows,
                in_dim,
                out_dim,
                accumulate,
            ),
            CudaBaseMatrix::Fp16(d_w) => self.launch_half_mm(
                sess,
                self.fn_nn_f16,
                d_x,
                d_w,
                d_y,
                m_rows,
                in_dim,
                out_dim,
                accumulate,
            ),
            CudaBaseMatrix::Bf16(d_w) => self.launch_half_mm(
                sess,
                self.fn_nn_bf16,
                d_x,
                d_w,
                d_y,
                m_rows,
                in_dim,
                out_dim,
                accumulate,
            ),
            CudaBaseMatrix::Nf4 {
                d_packed,
                d_scales,
                super_scale,
                block_size,
            } => self.launch_nf4_mm(
                sess,
                self.fn_nn_nf4,
                d_x,
                d_packed,
                d_scales,
                super_scale,
                block_size,
                d_y,
                m_rows,
                in_dim,
                out_dim,
                accumulate,
            ),
        }
    }

    /// Backward `dX`: `dX[m, in_dim] = (accumulate ? dX : 0) + dY[m, out_dim] @ W[in_dim, out_dim]^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_base_matmul_nt(
        &self,
        sess: &CudaTrainBackwardSession,
        d_g: u64,
        w: CudaBaseMatrix,
        d_dx: u64,
        m_rows: u32,
        in_dim: u32,
        out_dim: u32,
        accumulate: bool,
    ) -> CoreResult<()> {
        match w {
            CudaBaseMatrix::Fp32(d_w) => {
                sess.launch_matmul_nt_f32(d_g, d_w, d_dx, m_rows, in_dim, out_dim, accumulate)
            }
            CudaBaseMatrix::Fp16(d_w) => self.launch_half_mm(
                sess,
                self.fn_nt_f16,
                d_g,
                d_w,
                d_dx,
                m_rows,
                out_dim,
                in_dim,
                accumulate,
            ),
            CudaBaseMatrix::Bf16(d_w) => self.launch_half_mm(
                sess,
                self.fn_nt_bf16,
                d_g,
                d_w,
                d_dx,
                m_rows,
                out_dim,
                in_dim,
                accumulate,
            ),
            CudaBaseMatrix::Nf4 {
                d_packed,
                d_scales,
                super_scale,
                block_size,
            } => self.launch_nf4_mm(
                sess,
                self.fn_nt_nf4,
                d_g,
                d_packed,
                d_scales,
                super_scale,
                block_size,
                d_dx,
                m_rows,
                out_dim,
                in_dim,
                accumulate,
            ),
        }
    }

    /// Batched LoRA forward over any base-weight storage (`FP32 | FP16 | BF16 | NF4`):
    /// `Y = X @ W_base + (scaling * (X @ A)) @ B`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_lora_fwd_batched_base(
        &self,
        sess: &CudaTrainBackwardSession,
        d_x: u64,
        w: CudaBaseMatrix,
        d_a: u64,
        d_b: u64,
        d_mid: u64,
        d_y: u64,
        m_rows: u32,
        in_dim: u32,
        out_dim: u32,
        rank: u32,
        scaling: f32,
    ) -> CoreResult<()> {
        self.launch_base_matmul_nn(sess, d_x, w, 0, d_y, m_rows, in_dim, out_dim, false)?;
        sess.launch_matmul_f32(d_x, d_a, 0, d_mid, m_rows, in_dim, rank, false)?;
        sess.launch_scale_f32(d_mid, scaling, m_rows * rank)?;
        sess.launch_matmul_f32(d_mid, d_b, 0, d_y, m_rows, rank, out_dim, true)
    }

    /// Batched LoRA backward over any base-weight storage (`FP32 | FP16 | BF16 | NF4`):
    /// computes `dB`, `dA`, and optional chain-rule `dX = G @ W_base^T + (scaling * G @ B^T) @ A^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_lora_bwd_batched_base(
        &self,
        sess: &CudaTrainBackwardSession,
        d_x: u64,
        w: CudaBaseMatrix,
        d_a: u64,
        d_b: u64,
        d_g: u64,
        d_mid: u64,
        d_grad_a: u64,
        d_grad_b: u64,
        d_dx_or_zero: u64,
        m_rows: u32,
        in_dim: u32,
        out_dim: u32,
        rank: u32,
        scaling: f32,
    ) -> CoreResult<()> {
        sess.launch_matmul_f32(d_x, d_a, 0, d_mid, m_rows, in_dim, rank, false)?;
        sess.launch_scale_f32(d_mid, scaling, m_rows * rank)?;
        sess.launch_matmul_tn_f32(d_mid, d_g, d_grad_b, m_rows, rank, out_dim, true)?;
        sess.launch_matmul_nt_f32(d_g, d_b, d_mid, m_rows, rank, out_dim, false)?;
        sess.launch_scale_f32(d_mid, scaling, m_rows * rank)?;
        sess.launch_matmul_tn_f32(d_x, d_mid, d_grad_a, m_rows, in_dim, rank, true)?;
        if d_dx_or_zero != 0 {
            self.launch_base_matmul_nt(sess, d_g, w, d_dx_or_zero, m_rows, in_dim, out_dim, false)?;
            sess.launch_matmul_nt_f32(d_mid, d_a, d_dx_or_zero, m_rows, in_dim, rank, true)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_half_mm(
        &self,
        sess: &CudaTrainBackwardSession,
        func: usize,
        mut d_a: u64,
        mut d_b: u64,
        mut d_c: u64,
        m: u32,
        k: u32,
        n: u32,
        accumulate: bool,
    ) -> CoreResult<()> {
        self.driver.set_current_context(self.primary_ctx)?;
        let mut m_i = m as i32;
        let mut k_i = k as i32;
        let mut n_i = n as i32;
        let mut acc_i = i32::from(accumulate);
        let mut params: [*mut c_void; 7] = [
            core::ptr::addr_of_mut!(d_a).cast(),
            core::ptr::addr_of_mut!(d_b).cast(),
            core::ptr::addr_of_mut!(d_c).cast(),
            core::ptr::addr_of_mut!(m_i).cast(),
            core::ptr::addr_of_mut!(k_i).cast(),
            core::ptr::addr_of_mut!(n_i).cast(),
            core::ptr::addr_of_mut!(acc_i).cast(),
        ];
        let gx = n.div_ceil(16).max(1);
        let gy = m.div_ceil(16).max(1);
        unsafe {
            self.driver.launch_kernel_raw(
                func,
                [gx, gy, 1],
                [16, 16, 1],
                0,
                sess.stream(),
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_nf4_mm(
        &self,
        sess: &CudaTrainBackwardSession,
        func: usize,
        mut d_a: u64,
        mut d_packed: u64,
        mut d_scales: u64,
        mut super_scale: f32,
        mut block_size: u32,
        mut d_c: u64,
        m: u32,
        k: u32,
        n: u32,
        accumulate: bool,
    ) -> CoreResult<()> {
        self.driver.set_current_context(self.primary_ctx)?;
        let mut m_i = m as i32;
        let mut k_i = k as i32;
        let mut n_i = n as i32;
        let mut acc_i = i32::from(accumulate);
        let mut params: [*mut c_void; 10] = [
            core::ptr::addr_of_mut!(d_a).cast(),
            core::ptr::addr_of_mut!(d_packed).cast(),
            core::ptr::addr_of_mut!(d_scales).cast(),
            core::ptr::addr_of_mut!(super_scale).cast(),
            core::ptr::addr_of_mut!(block_size).cast(),
            core::ptr::addr_of_mut!(d_c).cast(),
            core::ptr::addr_of_mut!(m_i).cast(),
            core::ptr::addr_of_mut!(k_i).cast(),
            core::ptr::addr_of_mut!(n_i).cast(),
            core::ptr::addr_of_mut!(acc_i).cast(),
        ];
        let gx = n.div_ceil(16).max(1);
        let gy = m.div_ceil(16).max(1);
        unsafe {
            self.driver.launch_kernel_raw(
                func,
                [gx, gy, 1],
                [16, 16, 1],
                0,
                sess.stream(),
                &mut params,
            )
        }
    }
}

impl Drop for CudaTrainQloraExt {
    fn drop(&mut self) {
        let _ = self.driver.set_current_context(self.primary_ctx);
        self.driver.unload_module(self.module);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_and_bf16_roundtrip_accuracy() {
        for &x in &[0.0_f32, -0.0, 1.0, -1.0, 0.125, -3.5, 65504.0, 1e-4, -1e-4] {
            let bf = f32_to_bf16_bits(x);
            let bf_back = f32::from_bits(u32::from(bf) << 16);
            assert!((x - bf_back).abs() <= x.abs() * 0.01 + 1e-6);

            let h = f32_to_f16_bits(x);
            assert_eq!(h == 0 || h == 0x8000, x == 0.0);
        }
    }
}
