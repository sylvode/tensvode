//! Per-GPU CUDA worker state, monotonic VRAM LRU weight cache, and reusable scratch buffers.

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::collections::{HashMap, VecDeque};

use tensvode_core_error::CoreResult;
use tensvode_cuda_device::DynamicCudaDriver;

use super::{CUDA_DS41_MAX_BATCH, CudaDs41LinearRef};

#[derive(Clone, Copy)]
pub(super) struct Ds41CudaFuncs {
    pub(super) act_quant: usize,
    pub(super) fp8_gemm: usize,
    pub(super) mxfp4_gemm: usize,
    pub(super) bf16_gemm: usize,
    pub(super) ih4_gemm: usize,
    pub(super) wo_a_fp8: usize,
    pub(super) wo_a_bf16: usize,
    pub(super) wo_a_ih4: usize,
    pub(super) swiglu_mul: usize,
    pub(super) zero_f32: usize,
    pub(super) accum_add: usize,
    pub(super) rmsnorm_bf16: usize,
    pub(super) hc_pre_rmsnorm: usize,
    pub(super) hc_post_comb: usize,
    pub(super) rope_inplace: usize,
    pub(super) kv_ring_commit: usize,
}

#[derive(Clone, Copy)]
pub(super) struct CachedWeightPtrs {
    pub(super) primary: u64,
    pub(super) aux: u64,
    pub(super) bytes: usize,
}

pub(super) struct GpuWeightCache {
    pub(super) budget_bytes: usize,
    pub(super) used_bytes: usize,
    pub(super) map: HashMap<u64, CachedWeightPtrs>,
    pub(super) order: VecDeque<u64>,
}

impl GpuWeightCache {
    pub(super) fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub(super) fn get_or_upload(
        &mut self,
        driver: &DynamicCudaDriver,
        stream: usize,
        w: CudaDs41LinearRef<'_>,
    ) -> CoreResult<CachedWeightPtrs> {
        let key = w.cache_id();
        if key != 0
            && let Some(&hit) = self.map.get(&key)
        {
            return Ok(hit);
        }
        let (p_bytes, a_bytes): (&[u8], &[u8]) = match w {
            CudaDs41LinearRef::Fp8Block32 {
                weights, scales, ..
            } => (weights, scales),
            CudaDs41LinearRef::Mxfp4 { packed, scales, .. } => (packed, scales),
            CudaDs41LinearRef::Bf16 { data, .. } => (data, &[]),
            CudaDs41LinearRef::Ih4Swar {
                swar_words_bytes,
                scales_bytes,
                ..
            } => (swar_words_bytes, scales_bytes),
        };
        let p_alloc = p_bytes.len().max(256);
        let a_alloc = if a_bytes.is_empty() {
            0
        } else {
            a_bytes.len().max(256)
        };
        let need = p_alloc.saturating_add(a_alloc);

        // Evict oldest resident weights if budget would be exceeded (synchronize stream first!).
        if self.used_bytes.saturating_add(need) > self.budget_bytes && !self.order.is_empty() {
            driver.synchronize_stream(stream)?;
            while self.used_bytes.saturating_add(need) > self.budget_bytes
                && let Some(old_k) = self.order.pop_front()
            {
                if let Some(old) = self.map.remove(&old_k) {
                    if old.primary != 0 {
                        let _ = driver.free_device_bytes(old.primary);
                    }
                    if old.aux != 0 {
                        let _ = driver.free_device_bytes(old.aux);
                    }
                    self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
                }
            }
        }

        let primary = driver.alloc_device_bytes(p_alloc)?;
        if !p_bytes.is_empty() {
            if let Err(e) = driver.memcpy_htod_async(primary, p_bytes, stream) {
                let _ = driver.free_device_bytes(primary);
                return Err(e);
            }
        }
        let aux = if a_alloc > 0 {
            match driver.alloc_device_bytes(a_alloc) {
                Ok(ptr) => {
                    if let Err(e) = driver.memcpy_htod_async(ptr, a_bytes, stream) {
                        let _ = driver.free_device_bytes(ptr);
                        let _ = driver.free_device_bytes(primary);
                        return Err(e);
                    }
                    ptr
                }
                Err(e) => {
                    let _ = driver.free_device_bytes(primary);
                    return Err(e);
                }
            }
        } else {
            0
        };

        let entry = CachedWeightPtrs {
            primary,
            aux,
            bytes: need,
        };
        if key != 0 {
            self.map.insert(key, entry);
            self.order.push_back(key);
            self.used_bytes = self.used_bytes.saturating_add(need);
        }
        Ok(entry)
    }

    pub(super) fn free_all(&mut self, driver: &DynamicCudaDriver) {
        for (_, v) in self.map.drain() {
            if v.primary != 0 {
                let _ = driver.free_device_bytes(v.primary);
            }
            if v.aux != 0 {
                let _ = driver.free_device_bytes(v.aux);
            }
        }
        self.order.clear();
        self.used_bytes = 0;
    }
}

pub(super) struct GpuScratchBuf {
    pub(super) ptr: u64,
    pub(super) cap_bytes: usize,
}

impl GpuScratchBuf {
    pub(super) const fn empty() -> Self {
        Self {
            ptr: 0,
            cap_bytes: 0,
        }
    }

    pub(super) fn ensure(
        &mut self,
        driver: &DynamicCudaDriver,
        stream: usize,
        bytes: usize,
    ) -> CoreResult<u64> {
        let want = bytes.max(256);
        if self.ptr != 0 && self.cap_bytes >= want {
            return Ok(self.ptr);
        }
        if self.ptr != 0 {
            driver.synchronize_stream(stream)?;
            let _ = driver.free_device_bytes(self.ptr);
            self.ptr = 0;
            self.cap_bytes = 0;
        }
        let next_cap = want.next_power_of_two().max(4096);
        let p = driver.alloc_device_bytes(next_cap)?;
        self.ptr = p;
        self.cap_bytes = next_cap;
        Ok(p)
    }

    pub(super) fn free(&mut self, driver: &DynamicCudaDriver) {
        if self.ptr != 0 {
            let _ = driver.free_device_bytes(self.ptr);
            self.ptr = 0;
            self.cap_bytes = 0;
        }
    }
}

pub(super) struct GpuWorkerState {
    pub(super) ordinal: usize,
    pub(super) ctx: usize,
    pub(super) stream: usize,
    pub(super) module: usize,
    pub(super) funcs: Ds41CudaFuncs,
    pub(super) weights: GpuWeightCache,
    pub(super) d_x: GpuScratchBuf,
    pub(super) d_xq: GpuScratchBuf,
    pub(super) d_y: GpuScratchBuf,
    pub(super) d_gate: GpuScratchBuf,
    pub(super) d_up: GpuScratchBuf,
    pub(super) d_act: GpuScratchBuf,
    pub(super) d_act_q: GpuScratchBuf,
    pub(super) d_exp_out: GpuScratchBuf,
    pub(super) d_accum: GpuScratchBuf,
}

impl GpuWorkerState {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_linear(
        &mut self,
        driver: &DynamicCudaDriver,
        w: CudaDs41LinearRef<'_>,
        d_in: u64,
        d_out: u64,
        m_tokens: usize,
        token_mask: u32,
        round_bf16: bool,
    ) -> CoreResult<()> {
        let cached = self.weights.get_or_upload(driver, self.stream, w)?;
        let mut rows = w.rows() as u32;
        let mut cols = w.cols() as u32;
        let mut m_u32 = m_tokens as u32;
        let mut mask_u32 = token_mask;
        let mut rb_u32 = u32::from(round_bf16);
        let grid_x = rows.div_ceil(4).max(1);
        let grid = [grid_x, 1, 1];
        let block = [128, 1, 1];
        let mut p_ptr = cached.primary;
        let mut a_ptr = cached.aux;
        let mut x_ptr = d_in;
        let mut y_ptr = d_out;

        match w {
            CudaDs41LinearRef::Fp8Block32 { .. } => {
                let mut params: [*mut c_void; 9] = [
                    (&raw mut p_ptr).cast(),
                    (&raw mut a_ptr).cast(),
                    (&raw mut x_ptr).cast(),
                    (&raw mut y_ptr).cast(),
                    (&raw mut rows).cast(),
                    (&raw mut cols).cast(),
                    (&raw mut m_u32).cast(),
                    (&raw mut mask_u32).cast(),
                    (&raw mut rb_u32).cast(),
                ];
                unsafe {
                    driver.launch_kernel_raw(
                        self.funcs.fp8_gemm,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }
            CudaDs41LinearRef::Mxfp4 { .. } => {
                let mut params: [*mut c_void; 9] = [
                    (&raw mut p_ptr).cast(),
                    (&raw mut a_ptr).cast(),
                    (&raw mut x_ptr).cast(),
                    (&raw mut y_ptr).cast(),
                    (&raw mut rows).cast(),
                    (&raw mut cols).cast(),
                    (&raw mut m_u32).cast(),
                    (&raw mut mask_u32).cast(),
                    (&raw mut rb_u32).cast(),
                ];
                unsafe {
                    driver.launch_kernel_raw(
                        self.funcs.mxfp4_gemm,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }
            CudaDs41LinearRef::Bf16 { .. } => {
                let mut params: [*mut c_void; 8] = [
                    (&raw mut p_ptr).cast(),
                    (&raw mut x_ptr).cast(),
                    (&raw mut y_ptr).cast(),
                    (&raw mut rows).cast(),
                    (&raw mut cols).cast(),
                    (&raw mut m_u32).cast(),
                    (&raw mut mask_u32).cast(),
                    (&raw mut rb_u32).cast(),
                ];
                unsafe {
                    driver.launch_kernel_raw(
                        self.funcs.bf16_gemm,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }
            CudaDs41LinearRef::Ih4Swar {
                group_size,
                bits_per_4,
                ..
            } => {
                let mut gs = group_size as u32;
                let mut b4 = u32::from(bits_per_4);
                let quads_per_row = (cols / 4) as usize;
                let mut words_per_row =
                    (quads_per_row * usize::from(bits_per_4)).div_ceil(32) as u32;
                let mut groups_per_row = w.cols().div_ceil(group_size) as u32;
                let mut params: [*mut c_void; 13] = [
                    (&raw mut p_ptr).cast(),
                    (&raw mut a_ptr).cast(),
                    (&raw mut x_ptr).cast(),
                    (&raw mut y_ptr).cast(),
                    (&raw mut rows).cast(),
                    (&raw mut cols).cast(),
                    (&raw mut gs).cast(),
                    (&raw mut b4).cast(),
                    (&raw mut words_per_row).cast(),
                    (&raw mut groups_per_row).cast(),
                    (&raw mut m_u32).cast(),
                    (&raw mut mask_u32).cast(),
                    (&raw mut rb_u32).cast(),
                ];
                unsafe {
                    driver.launch_kernel_raw(
                        self.funcs.ih4_gemm,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }
        }
        // Free ephemeral uncached allocations (key == 0) immediately after stream sync.
        if w.cache_id() == 0 {
            driver.synchronize_stream(self.stream)?;
            if cached.primary != 0 {
                let _ = driver.free_device_bytes(cached.primary);
            }
            if cached.aux != 0 {
                let _ = driver.free_device_bytes(cached.aux);
            }
        }
        Ok(())
    }

    pub(super) fn launch_act_quant(
        &self,
        driver: &DynamicCudaDriver,
        d_src: u64,
        d_dst: u64,
        cols: usize,
        m_tokens: usize,
    ) -> CoreResult<()> {
        let mut src_p = d_src;
        let mut dst_p = d_dst;
        let mut cols_u32 = cols as u32;
        let mut m_u32 = m_tokens as u32;
        let n_blocks_32 = cols_u32.div_ceil(32);
        let grid_x = n_blocks_32.div_ceil(4).max(1);
        let mut params: [*mut c_void; 4] = [
            (&raw mut src_p).cast(),
            (&raw mut dst_p).cast(),
            (&raw mut cols_u32).cast(),
            (&raw mut m_u32).cast(),
        ];
        unsafe {
            driver.launch_kernel_raw(
                self.funcs.act_quant,
                [grid_x, m_u32.max(1), 1],
                [128, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    pub(super) fn launch_zero(
        &self,
        driver: &DynamicCudaDriver,
        d_dst: u64,
        len: usize,
    ) -> CoreResult<()> {
        let mut dst_p = d_dst;
        let mut len_u32 = len as u32;
        let mut params: [*mut c_void; 2] = [(&raw mut dst_p).cast(), (&raw mut len_u32).cast()];
        unsafe {
            driver.launch_kernel_raw(
                self.funcs.zero_f32,
                [len_u32.div_ceil(256).max(1), 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_swiglu_mul(
        &self,
        driver: &DynamicCudaDriver,
        d_gate: u64,
        d_up: u64,
        d_out: u64,
        inter: usize,
        m_tokens: usize,
        token_mask: u32,
        limit: f32,
        rw: [f32; CUDA_DS41_MAX_BATCH],
    ) -> CoreResult<()> {
        let mut g_p = d_gate;
        let mut u_p = d_up;
        let mut o_p = d_out;
        let mut inter_u32 = inter as u32;
        let mut m_u32 = m_tokens as u32;
        let mut mask_u32 = token_mask;
        let mut lim = limit;
        let mut r0 = rw[0];
        let mut r1 = rw[1];
        let mut r2 = rw[2];
        let mut r3 = rw[3];
        let mut r4 = rw[4];
        let mut r5 = rw[5];
        let mut r6 = rw[6];
        let mut r7 = rw[7];
        let mut params: [*mut c_void; 15] = [
            (&raw mut g_p).cast(),
            (&raw mut u_p).cast(),
            (&raw mut o_p).cast(),
            (&raw mut inter_u32).cast(),
            (&raw mut m_u32).cast(),
            (&raw mut mask_u32).cast(),
            (&raw mut lim).cast(),
            (&raw mut r0).cast(),
            (&raw mut r1).cast(),
            (&raw mut r2).cast(),
            (&raw mut r3).cast(),
            (&raw mut r4).cast(),
            (&raw mut r5).cast(),
            (&raw mut r6).cast(),
            (&raw mut r7).cast(),
        ];
        unsafe {
            driver.launch_kernel_raw(
                self.funcs.swiglu_mul,
                [inter_u32.div_ceil(256).max(1), m_u32.max(1), 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    pub(super) fn launch_accum_add(
        &self,
        driver: &DynamicCudaDriver,
        d_dst: u64,
        d_src: u64,
        dim: usize,
        m_tokens: usize,
        token_mask: u32,
    ) -> CoreResult<()> {
        let mut dst_p = d_dst;
        let mut src_p = d_src;
        let mut dim_u32 = dim as u32;
        let mut m_u32 = m_tokens as u32;
        let mut mask_u32 = token_mask;
        let mut params: [*mut c_void; 5] = [
            (&raw mut dst_p).cast(),
            (&raw mut src_p).cast(),
            (&raw mut dim_u32).cast(),
            (&raw mut m_u32).cast(),
            (&raw mut mask_u32).cast(),
        ];
        unsafe {
            driver.launch_kernel_raw(
                self.funcs.accum_add,
                [dim_u32.div_ceil(256).max(1), m_u32.max(1), 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_rmsnorm_bf16(
        &self,
        driver: &DynamicCudaDriver,
        d_x: u64,
        d_w: u64,
        d_y: u64,
        dim: usize,
        m_tokens: usize,
        eps: f32,
    ) -> CoreResult<()> {
        let mut x_p = d_x;
        let mut w_p = d_w;
        let mut y_p = d_y;
        let mut dim_u32 = dim as u32;
        let mut m_u32 = m_tokens as u32;
        let mut eps_f = eps;
        let mut params: [*mut c_void; 6] = [
            (&raw mut x_p).cast(),
            (&raw mut w_p).cast(),
            (&raw mut y_p).cast(),
            (&raw mut dim_u32).cast(),
            (&raw mut m_u32).cast(),
            (&raw mut eps_f).cast(),
        ];
        unsafe {
            driver.launch_kernel_raw(
                self.funcs.rmsnorm_bf16,
                [m_u32.max(1), 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_hc_pre_rmsnorm(
        &self,
        driver: &DynamicCudaDriver,
        d_h4: u64,
        d_pre_mix: u64,
        d_w: u64,
        d_y: u64,
        dim: usize,
        m_tokens: usize,
        eps: f32,
    ) -> CoreResult<()> {
        let mut h4_p = d_h4;
        let mut pm_p = d_pre_mix;
        let mut w_p = d_w;
        let mut y_p = d_y;
        let mut dim_u32 = dim as u32;
        let mut m_u32 = m_tokens as u32;
        let mut eps_f = eps;
        let mut params: [*mut c_void; 7] = [
            (&raw mut h4_p).cast(),
            (&raw mut pm_p).cast(),
            (&raw mut w_p).cast(),
            (&raw mut y_p).cast(),
            (&raw mut dim_u32).cast(),
            (&raw mut m_u32).cast(),
            (&raw mut eps_f).cast(),
        ];
        unsafe {
            driver.launch_kernel_raw(
                self.funcs.hc_pre_rmsnorm,
                [m_u32.max(1), 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_hc_post_comb(
        &self,
        driver: &DynamicCudaDriver,
        d_h4_in: u64,
        d_sub_out: u64,
        d_post: u64,
        d_comb: u64,
        d_h4_out: u64,
        dim: usize,
        m_tokens: usize,
    ) -> CoreResult<()> {
        let mut hin_p = d_h4_in;
        let mut sub_p = d_sub_out;
        let mut post_p = d_post;
        let mut comb_p = d_comb;
        let mut hout_p = d_h4_out;
        let mut dim_u32 = dim as u32;
        let mut m_u32 = m_tokens as u32;
        let mut params: [*mut c_void; 7] = [
            (&raw mut hin_p).cast(),
            (&raw mut sub_p).cast(),
            (&raw mut post_p).cast(),
            (&raw mut comb_p).cast(),
            (&raw mut hout_p).cast(),
            (&raw mut dim_u32).cast(),
            (&raw mut m_u32).cast(),
        ];
        unsafe {
            driver.launch_kernel_raw(
                self.funcs.hc_post_comb,
                [dim_u32.div_ceil(256).max(1), m_u32.max(1), 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_rope_inplace(
        &self,
        driver: &DynamicCudaDriver,
        d_data: u64,
        d_sincos: u64,
        n_heads: usize,
        head_dim: usize,
        half_rd: usize,
        m_tokens: usize,
        inverse: bool,
    ) -> CoreResult<()> {
        let mut data_p = d_data;
        let mut sc_p = d_sincos;
        let mut nh_u32 = n_heads as u32;
        let mut hd_u32 = head_dim as u32;
        let mut hrd_u32 = half_rd as u32;
        let mut m_u32 = m_tokens as u32;
        let mut inv_u32 = u32::from(inverse);
        let mut params: [*mut c_void; 7] = [
            (&raw mut data_p).cast(),
            (&raw mut sc_p).cast(),
            (&raw mut nh_u32).cast(),
            (&raw mut hd_u32).cast(),
            (&raw mut hrd_u32).cast(),
            (&raw mut m_u32).cast(),
            (&raw mut inv_u32).cast(),
        ];
        unsafe {
            driver.launch_kernel_raw(
                self.funcs.rope_inplace,
                [hrd_u32.div_ceil(64).max(1), nh_u32.max(1), m_u32.max(1)],
                [64, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_kv_ring_commit(
        &self,
        driver: &DynamicCudaDriver,
        d_new_kv: u64,
        d_win_kv: u64,
        d_step_pos: u64,
        head_dim: usize,
        win_size: usize,
        m_tokens: usize,
    ) -> CoreResult<()> {
        let mut new_p = d_new_kv;
        let mut win_p = d_win_kv;
        let mut pos_p = d_step_pos;
        let mut hd_u32 = head_dim as u32;
        let mut win_u32 = win_size as u32;
        let mut m_u32 = m_tokens as u32;
        let mut params: [*mut c_void; 6] = [
            (&raw mut new_p).cast(),
            (&raw mut win_p).cast(),
            (&raw mut pos_p).cast(),
            (&raw mut hd_u32).cast(),
            (&raw mut win_u32).cast(),
            (&raw mut m_u32).cast(),
        ];
        unsafe {
            driver.launch_kernel_raw(
                self.funcs.kv_ring_commit,
                [hd_u32.div_ceil(256).max(1), m_u32.max(1), 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    pub(super) fn destroy(&mut self, driver: &DynamicCudaDriver) {
        let _ = driver.set_current_context(self.ctx);
        let _ = driver.synchronize_stream(self.stream);
        self.weights.free_all(driver);
        self.d_x.free(driver);
        self.d_xq.free(driver);
        self.d_y.free(driver);
        self.d_gate.free(driver);
        self.d_up.free(driver);
        self.d_act.free(driver);
        self.d_act_q.free(driver);
        self.d_exp_out.free(driver);
        self.d_accum.free(driver);
        driver.unload_module(self.module);
        driver.destroy_stream(self.stream);
        driver.release_primary_context(self.ordinal);
    }
}
