#![allow(unsafe_code)]

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use super::{Ds41PipeLayerAttnArgs, Ds41ResidentExpertRef, Ds41ResidentLinearRef};

/// 4-byte-aligned host weight buffer (non-Metal fallback for [`Ds41SharedBuffer`]).
#[derive(Clone)]
pub struct Ds41SharedBuffer {
    words: Vec<u32>,
    byte_len: usize,
}

impl core::fmt::Debug for Ds41SharedBuffer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Ds41SharedBuffer")
            .field("byte_len", &self.byte_len)
            .field("metal", &false)
            .finish()
    }
}

impl Ds41SharedBuffer {
    pub fn alloc_zeroed(byte_len: usize) -> CoreResult<Self> {
        Ok(Self {
            words: vec![0_u32; byte_len.div_ceil(4)],
            byte_len,
        })
    }

    pub fn from_bytes(bytes: &[u8]) -> CoreResult<Self> {
        let mut sb = Self::alloc_zeroed(bytes.len())?;
        if !bytes.is_empty() {
            sb.as_bytes_mut().copy_from_slice(bytes);
        }
        Ok(sb)
    }

    pub fn from_u16_slice(data: &[u16]) -> CoreResult<Self> {
        let mut sb = Self::alloc_zeroed(data.len().saturating_mul(2))?;
        if !data.is_empty() {
            let dst = sb.as_bytes_mut();
            for (i, &w) in data.iter().enumerate() {
                let le = w.to_le_bytes();
                dst[i * 2] = le[0];
                dst[i * 2 + 1] = le[1];
            }
        }
        Ok(sb)
    }

    pub fn from_u32_slice(data: &[u32]) -> CoreResult<Self> {
        Ok(Self {
            words: data.to_vec(),
            byte_len: data.len().saturating_mul(4),
        })
    }

    pub fn from_f32_slice(data: &[f32]) -> CoreResult<Self> {
        Ok(Self {
            words: data.iter().map(|&v| v.to_bits()).collect(),
            byte_len: data.len().saturating_mul(4),
        })
    }

    #[must_use]
    pub fn as_f32_slice(&self) -> &[f32] {
        let n = self.byte_len / 4;
        if n == 0 {
            return &[];
        }
        unsafe { core::slice::from_raw_parts(self.words.as_ptr().cast::<f32>(), n) }
    }

    #[must_use]
    pub fn as_f32_slice_mut(&mut self) -> &mut [f32] {
        let n = self.byte_len / 4;
        if n == 0 {
            return &mut [];
        }
        unsafe { core::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast::<f32>(), n) }
    }

    #[must_use]
    pub fn as_u32_slice(&self) -> &[u32] {
        let n = self.byte_len / 4;
        &self.words[..n]
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.byte_len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    #[must_use]
    pub const fn is_metal_backed(&self) -> bool {
        false
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        if self.byte_len == 0 {
            return &[];
        }
        // SAFETY: `words.len() * 4 >= self.byte_len`, `u8` has alignment 1.
        unsafe { core::slice::from_raw_parts(self.words.as_ptr().cast::<u8>(), self.byte_len) }
    }

    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.byte_len == 0 {
            return &mut [];
        }
        // SAFETY: `words.len() * 4 >= self.byte_len`, exclusive `&mut self`.
        unsafe {
            core::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast::<u8>(), self.byte_len)
        }
    }

    #[must_use]
    pub fn as_u16_slice(&self) -> &[u16] {
        let n = self.byte_len / 2;
        if n == 0 {
            return &[];
        }
        // SAFETY: `Vec<u32>` is 4-byte aligned (>= 2) and `words.len() * 2 >= n`.
        unsafe { core::slice::from_raw_parts(self.words.as_ptr().cast::<u16>(), n) }
    }
}

fn unsupported(ctx: &'static str) -> CoreError {
    CoreError::quant(
        QuantErrorCode::KernelUnsupported,
        ctx,
        "live DS4.1 Metal GPU GEMV requires macOS/iOS with feature = \"metal\"",
    )
}

#[must_use]
pub const fn gpu_ds41_recommended_working_set_bytes() -> Option<usize> {
    None
}

pub fn gpu_ds41_fp8_32x32_gemv(
    _weights: &[u8],
    _scales: &[u8],
    _x: &[f32],
    _rows: usize,
    _cols: usize,
) -> CoreResult<Vec<f32>> {
    Err(unsupported("gpu_ds41_fp8_32x32_gemv"))
}

pub fn gpu_ds41_mxfp4_gemv(
    _w_packed: &[u8],
    _w_scales: &[u8],
    _x: &[f32],
    _rows: usize,
    _cols: usize,
) -> CoreResult<Vec<f32>> {
    Err(unsupported("gpu_ds41_mxfp4_gemv"))
}

pub fn gpu_ds41_bf16_gemv(
    _w_bf16: &[u16],
    _x: &[f32],
    _rows: usize,
    _cols: usize,
) -> CoreResult<Vec<f32>> {
    Err(unsupported("gpu_ds41_bf16_gemv"))
}

pub fn gpu_ds41_resident_gemv(
    _w: Ds41ResidentLinearRef<'_>,
    _x: &[f32],
    _round_bf16: bool,
) -> CoreResult<Vec<f32>> {
    Err(unsupported("gpu_ds41_resident_gemv"))
}

pub fn gpu_ds41_resident_gemv_pair(
    _w1: Ds41ResidentLinearRef<'_>,
    _w2: Ds41ResidentLinearRef<'_>,
    _x: &[f32],
    _round_bf16: bool,
) -> CoreResult<(Vec<f32>, Vec<f32>)> {
    Err(unsupported("gpu_ds41_resident_gemv_pair"))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gpu_ds41_resident_qkv_fused(
    _wq_a: Ds41ResidentLinearRef<'_>,
    _q_norm: &[f32],
    _rms_eps: f64,
    _wq_b: Ds41ResidentLinearRef<'_>,
    _wkv: Ds41ResidentLinearRef<'_>,
    _x: &[f32],
) -> CoreResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    Err(unsupported("gpu_ds41_resident_qkv_fused"))
}

pub fn gpu_ds41_resident_wo_ab(
    _wo_a: Ds41ResidentLinearRef<'_>,
    _o_groups: usize,
    _o_rank: usize,
    _group_in: usize,
    _wo_b: Ds41ResidentLinearRef<'_>,
    _o_flat_raw: &[f32],
) -> CoreResult<Vec<f32>> {
    Err(unsupported("gpu_ds41_resident_wo_ab"))
}

pub fn gpu_ds41_resident_moe_fused(
    _x_raw: &[f32],
    _routed: &[Ds41ResidentExpertRef<'_>],
    _shared: Ds41ResidentExpertRef<'_>,
    _swiglu_limit: f32,
) -> CoreResult<Vec<f32>> {
    Err(unsupported("gpu_ds41_resident_moe_fused"))
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_ds41_resident_sparse_attn_wo_ab(
    _q_flat: &[f32],
    _window_kv: &Ds41SharedBuffer,
    _win_valid: usize,
    _comp_packed: Option<&Ds41SharedBuffer>,
    _comp_scales: Option<&Ds41SharedBuffer>,
    _comp_idxs: &[i32],
    _comp_offset: i32,
    _comp_len: usize,
    _attn_sink: &Ds41SharedBuffer,
    _rope_sincos: &[(f32, f32)],
    _n_heads: usize,
    _head_dim: usize,
    _wo_a: Ds41ResidentLinearRef<'_>,
    _o_groups: usize,
    _o_rank: usize,
    _group_in: usize,
    _wo_b: Ds41ResidentLinearRef<'_>,
) -> CoreResult<Vec<f32>> {
    Err(unsupported("gpu_ds41_resident_sparse_attn_wo_ab"))
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_ds41_indexer_score_fp4(
    _k_packed: &Ds41SharedBuffer,
    _k_scales: &Ds41SharedBuffer,
    _q: &[f32],
    _w_proj: &[f32],
    _avail_k: usize,
    _q_comp_len: usize,
    _n_ih: usize,
    _ihd: usize,
) -> CoreResult<Vec<f32>> {
    Err(unsupported("gpu_ds41_indexer_score_fp4"))
}

/// Non-Metal stub for [`Ds41MetalDecodePipe`].
pub struct Ds41MetalDecodePipe;

impl Ds41MetalDecodePipe {
    #[allow(clippy::too_many_arguments)]
    pub fn begin(
        _h4_init: &[f32],
        _pre_mix_init: &[f32; 4],
        _dim: usize,
        _max_q_out: usize,
        _max_o_flat: usize,
        _max_mid: usize,
        _max_inter: usize,
        _max_routed_plus_shared: usize,
        _max_experts: usize,
        _max_comp_idxs: usize,
        _max_vocab: usize,
    ) -> CoreResult<Self> {
        Err(unsupported("Ds41MetalDecodePipe::begin"))
    }

    pub fn run_layer_attn_through_gate(
        &mut self,
        _args: &Ds41PipeLayerAttnArgs<'_>,
    ) -> CoreResult<(Vec<usize>, Vec<f32>)> {
        Err(unsupported(
            "Ds41MetalDecodePipe::run_layer_attn_through_gate",
        ))
    }

    pub fn encode_layer_moe_and_hc_post(
        &mut self,
        _routed: &[Ds41ResidentExpertRef<'_>],
        _shared: Ds41ResidentExpertRef<'_>,
        _swiglu_limit: f32,
    ) -> CoreResult<()> {
        Err(unsupported(
            "Ds41MetalDecodePipe::encode_layer_moe_and_hc_post",
        ))
    }

    pub fn read_normed_x(&mut self) -> CoreResult<Vec<f32>> {
        Err(unsupported("Ds41MetalDecodePipe::read_normed_x"))
    }

    pub fn sync_read_state(&mut self) -> CoreResult<(Vec<f32>, [f32; 4])> {
        Err(unsupported("Ds41MetalDecodePipe::sync_read_state"))
    }

    pub fn upload_state(&mut self, _h4: &[f32], _pre_mix: &[f32; 4]) -> CoreResult<()> {
        Err(unsupported("Ds41MetalDecodePipe::upload_state"))
    }

    pub fn finish_with_final_norm_and_lm_head(
        self,
        _final_norm: &Ds41SharedBuffer,
        _rms_eps: f64,
        _lm_head: Ds41ResidentLinearRef<'_>,
    ) -> CoreResult<Vec<f32>> {
        Err(unsupported(
            "Ds41MetalDecodePipe::finish_with_final_norm_and_lm_head",
        ))
    }
}
