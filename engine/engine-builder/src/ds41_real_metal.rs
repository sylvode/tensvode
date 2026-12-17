//! Apple Silicon resident Metal GPU adapter + unified zero-copy [`Ds41WeightBuf`] storage for
//! [`crate::ds41_real_weights`] and [`crate::ds41_real_forward`].

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod imp {
    use tensvode_core_error::CoreResult;
    use tensvode_metal_core::{
        Ds41ResidentExpertRef, Ds41ResidentLinearRef, Ds41SharedBuffer, gpu_ds41_indexer_score_fp4,
        gpu_ds41_recommended_working_set_bytes, gpu_ds41_resident_gemv,
        gpu_ds41_resident_gemv_pair, gpu_ds41_resident_moe_fused, gpu_ds41_resident_qkv_fused,
        gpu_ds41_resident_wo_ab,
    };

    use crate::ds41_real_weights::{Ds41ExpertWeights, Ds41LinearWeight};

    /// Zero-copy UMA `MTLBuffer` (`StorageModeShared`) backing weight tensors on Apple Silicon.
    pub type Ds41WeightBuf = Ds41SharedBuffer;

    #[must_use]
    pub fn recommended_expert_cache_bytes() -> Option<usize> {
        let ws = gpu_ds41_recommended_working_set_bytes()?;
        // Reserve ~28 GiB for fixed 40-layer backbone (~11 GB) + 1M KV (~1 GB) + macOS headroom.
        let reserve = 28_usize * 1024 * 1024 * 1024;
        if ws > reserve + 32 * 1024 * 1024 * 1024 {
            let budget = (ws - reserve).min(80_usize * 1024 * 1024 * 1024);
            Some(budget)
        } else {
            None
        }
    }

    fn as_resident_ref(w: &Ds41LinearWeight) -> Option<Ds41ResidentLinearRef<'_>> {
        match w {
            Ds41LinearWeight::Fp8Block32 {
                rows,
                cols,
                weights,
                scales,
            } => Some(Ds41ResidentLinearRef::Fp8Block32 {
                weights,
                scales,
                rows: *rows,
                cols: *cols,
            }),
            Ds41LinearWeight::Mxfp4 {
                rows,
                cols,
                i8_packed,
                scales,
            } => Some(Ds41ResidentLinearRef::Mxfp4 {
                packed: i8_packed,
                scales,
                rows: *rows,
                cols: *cols,
            }),
            Ds41LinearWeight::Bf16 { rows, cols, data } => Some(Ds41ResidentLinearRef::Bf16 {
                data,
                rows: *rows,
                cols: *cols,
            }),
            Ds41LinearWeight::F32 { .. } | Ds41LinearWeight::QuantMatrix(_) => None,
        }
    }

    pub(crate) fn try_metal_resident_gemv(
        w: &Ds41LinearWeight,
        x: &[f32],
        round_bf16: bool,
    ) -> Option<CoreResult<Vec<f32>>> {
        let r = as_resident_ref(w)?;
        // Dispatch resident Metal GPU for all non-trivial projections (zero buffer copy!).
        if r.rows().saturating_mul(r.cols()) < 16_384 {
            return None;
        }
        Some(gpu_ds41_resident_gemv(r, x, round_bf16))
    }

    pub(crate) fn try_metal_resident_gemv_pair(
        w1: &Ds41LinearWeight,
        w2: &Ds41LinearWeight,
        x: &[f32],
        round_bf16: bool,
    ) -> Option<CoreResult<(Vec<f32>, Vec<f32>)>> {
        let r1 = as_resident_ref(w1)?;
        let r2 = as_resident_ref(w2)?;
        if r1.rows().saturating_mul(r1.cols()) < 16_384
            && r2.rows().saturating_mul(r2.cols()) < 16_384
        {
            return None;
        }
        Some(gpu_ds41_resident_gemv_pair(r1, r2, x, round_bf16))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn try_metal_resident_qkv_fused(
        wq_a: &Ds41LinearWeight,
        q_norm: &[f32],
        rms_eps: f64,
        wq_b: &Ds41LinearWeight,
        wkv: &Ds41LinearWeight,
        x: &[f32],
    ) -> Option<CoreResult<(Vec<f32>, Vec<f32>, Vec<f32>)>> {
        let ra = as_resident_ref(wq_a)?;
        let rb = as_resident_ref(wq_b)?;
        let rkv = as_resident_ref(wkv)?;
        if rb.rows().saturating_mul(rb.cols()) < 16_384 {
            return None;
        }
        Some(gpu_ds41_resident_qkv_fused(ra, q_norm, rms_eps, rb, rkv, x))
    }

    pub(crate) fn try_metal_resident_wo_ab(
        wo_a: &Ds41LinearWeight,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        wo_b: &Ds41LinearWeight,
        o_flat_raw: &[f32],
    ) -> Option<CoreResult<Vec<f32>>> {
        let ra = as_resident_ref(wo_a)?;
        let rb = as_resident_ref(wo_b)?;
        if matches!(ra, Ds41ResidentLinearRef::Mxfp4 { .. }) {
            return None;
        }
        if o_groups.saturating_mul(o_rank).saturating_mul(group_in) < 16_384 {
            return None;
        }
        Some(gpu_ds41_resident_wo_ab(
            ra, o_groups, o_rank, group_in, rb, o_flat_raw,
        ))
    }

    pub(crate) fn try_metal_resident_moe_fused(
        x_raw: &[f32],
        routed: &[(&Ds41ExpertWeights, f32)],
        shared_w1: &Ds41LinearWeight,
        shared_w2: &Ds41LinearWeight,
        shared_w3: &Ds41LinearWeight,
        swiglu_limit: f32,
    ) -> Option<CoreResult<Vec<f32>>> {
        let sh = Ds41ResidentExpertRef {
            w1: as_resident_ref(shared_w1)?,
            w2: as_resident_ref(shared_w2)?,
            w3: as_resident_ref(shared_w3)?,
            route_weight: 1.0,
        };
        if sh.w1.rows().saturating_mul(sh.w1.cols()) < 16_384 {
            return None;
        }
        let mut r_refs = Vec::with_capacity(routed.len());
        for &(exp, rw) in routed {
            r_refs.push(Ds41ResidentExpertRef {
                w1: as_resident_ref(&exp.w1)?,
                w2: as_resident_ref(&exp.w2)?,
                w3: as_resident_ref(&exp.w3)?,
                route_weight: rw,
            });
        }
        Some(gpu_ds41_resident_moe_fused(
            x_raw,
            &r_refs,
            sh,
            swiglu_limit,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_metal_indexer_score_fp4(
        k_packed: &Ds41WeightBuf,
        k_scales: &Ds41WeightBuf,
        q: &[f32],
        w_proj: &[f32],
        avail_k: usize,
        q_comp_len: usize,
        n_ih: usize,
        ihd: usize,
    ) -> Option<CoreResult<Vec<f32>>> {
        if avail_k < 256 {
            return None;
        }
        Some(gpu_ds41_indexer_score_fp4(
            k_packed, k_scales, q, w_proj, avail_k, q_comp_len, n_ih, ihd,
        ))
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
#[allow(unsafe_code)]
mod imp {
    use tensvode_core_error::CoreResult;

    use crate::ds41_real_weights::{Ds41ExpertWeights, Ds41LinearWeight};

    /// 4-byte-aligned host weight buffer (non-Metal fallback matching `Ds41SharedBuffer`).
    #[derive(Clone)]
    pub struct Ds41WeightBuf {
        words: Vec<u32>,
        byte_len: usize,
    }

    impl core::fmt::Debug for Ds41WeightBuf {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("Ds41WeightBuf")
                .field("byte_len", &self.byte_len)
                .field("metal", &false)
                .finish()
        }
    }

    impl Ds41WeightBuf {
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

        #[must_use]
        pub const fn len(&self) -> usize {
            self.byte_len
        }

        #[must_use]
        pub const fn is_empty(&self) -> bool {
            self.byte_len == 0
        }

        #[must_use]
        pub fn as_bytes(&self) -> &[u8] {
            if self.byte_len == 0 {
                return &[];
            }
            // SAFETY: `words.len() * 4 >= self.byte_len`.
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

    #[must_use]
    pub const fn recommended_expert_cache_bytes() -> Option<usize> {
        None
    }

    pub(crate) fn try_metal_resident_gemv(
        _w: &Ds41LinearWeight,
        _x: &[f32],
        _round_bf16: bool,
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }

    pub(crate) fn try_metal_resident_gemv_pair(
        _w1: &Ds41LinearWeight,
        _w2: &Ds41LinearWeight,
        _x: &[f32],
        _round_bf16: bool,
    ) -> Option<CoreResult<(Vec<f32>, Vec<f32>)>> {
        None
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn try_metal_resident_qkv_fused(
        _wq_a: &Ds41LinearWeight,
        _q_norm: &[f32],
        _rms_eps: f64,
        _wq_b: &Ds41LinearWeight,
        _wkv: &Ds41LinearWeight,
        _x: &[f32],
    ) -> Option<CoreResult<(Vec<f32>, Vec<f32>, Vec<f32>)>> {
        None
    }

    pub(crate) fn try_metal_resident_wo_ab(
        _wo_a: &Ds41LinearWeight,
        _o_groups: usize,
        _o_rank: usize,
        _group_in: usize,
        _wo_b: &Ds41LinearWeight,
        _o_flat_raw: &[f32],
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }

    pub(crate) fn try_metal_resident_moe_fused(
        _x_raw: &[f32],
        _routed: &[(&Ds41ExpertWeights, f32)],
        _shared_w1: &Ds41LinearWeight,
        _shared_w2: &Ds41LinearWeight,
        _shared_w3: &Ds41LinearWeight,
        _swiglu_limit: f32,
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_metal_indexer_score_fp4(
        _k_packed: &Ds41WeightBuf,
        _k_scales: &Ds41WeightBuf,
        _q: &[f32],
        _w_proj: &[f32],
        _avail_k: usize,
        _q_comp_len: usize,
        _n_ih: usize,
        _ihd: usize,
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }
}

pub use imp::Ds41WeightBuf;
pub(crate) use imp::{
    recommended_expert_cache_bytes, try_metal_indexer_score_fp4, try_metal_resident_gemv,
    try_metal_resident_gemv_pair, try_metal_resident_moe_fused, try_metal_resident_qkv_fused,
    try_metal_resident_wo_ab,
};
