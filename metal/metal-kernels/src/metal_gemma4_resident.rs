//! Single-`MTLCommandBuffer` GPU-resident Gemma 4 / Gemma 3 / HunYuanDense inference session
//! on Apple Silicon Metal with shared-weight multi-slot concurrency (`clone_shared_slot`).
//!
//! Direct quantized weight execution (`Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F16`, `F32`)
//! with zero FP32 host inflation, SWA ring-buffer + Global dynamic-growth 1M KV cache,
//! Grouped-MQA/GQA Split-KV FlashDecoding (`seq >= 32`), dual-path Apple M5 Metal 4 NAX /
//! M1..M4 `simdgroup_half8x8` batched prefill (`BM=32/64`, chunks up to `256` tokens),
//! single-CB multi-chunk prefill segments, and sub-millisecond blit prefix snapshots.

pub use crate::metal_gemma4_types::{
    GEMMA4_MAX_PREFILL_BATCH, Gemma4ArchParams, Gemma4BatchDecodeInput, Gemma4BatchDecodeOutput,
    Gemma4BatchPrefillItem, Gemma4LayerUpload, Gemma4ModelUpload, Gemma4QuantKind,
    Gemma4QuantMatrixUpload, Gemma4ResidentConfig, compute_gemma4_inv_freqs_f32,
    validate_gemma4_upload,
};

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
    use std::sync::Arc;

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice};

    use crate::metal_gemma4_fast_msl::MSL_GEMMA4_FAST_KERNELS;
    use crate::metal_gemma4_kquant_msl::MSL_KQUANT_FAST_KERNELS;
    use crate::metal_gemma4_resident_msl::msl_gemma4_kernels;
    use crate::metal_gemma4_state::{
        Buf, Gemma4SharedWeights, GpuKv, GpuLayer, GpuMat, MtlBuf, SPLITKV_MAX_SPLITS, ScratchBufs,
        alloc_slot_state, alloc_zeroed, blit_copy, build_psos, dispatch, dispatch_off, k1,
        maybe_barrier, sz, up_f32, up_f32_opt, up_mat, up_mat_opt, write_slice, zero_buf,
    };
    use crate::metal_gpu_exec::imp::{
        alloc_shared_buffer, check_command_buffer_status, compile_library,
        compile_with_optional_metal4_nax, read_shared_output_buffer, read_shared_u32_scalar,
    };
    use crate::metal_resident_1m::next_growing_kv_capacity;

    use super::{
        GEMMA4_MAX_PREFILL_BATCH, Gemma4ModelUpload, Gemma4QuantKind, Gemma4QuantMatrixUpload,
        compute_gemma4_inv_freqs_f32, validate_gemma4_upload,
    };

    pub(super) const SPLITKV_THRESHOLD: usize = 32;
    const GEMM_NAX_MIN_M: usize = 8;

    /// Compact GPU snapshot of a Gemma 4 prefix covering ONLY the `n_layer_kv` KV layers.
    pub struct Gemma4PrefixSnapshot {
        prefix_len: usize,
        domain_id: u64,
        swa_slots: usize,
        layout: [usize; 5],        // [num_swa, num_glob, num_kvh, hd_swa, hd_glob]
        bufs: [Option<MtlBuf>; 4], // [swa_k, swa_v, glob_k, glob_v]
        bytes: [usize; 2],         // [swa_bytes, glob_bytes]
        zeroized: bool,
    }

    // SAFETY: All MTLBuffers inside Gemma4PrefixSnapshot are exclusively owned.
    unsafe impl Send for Gemma4PrefixSnapshot {}

    impl core::fmt::Debug for Gemma4PrefixSnapshot {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("Gemma4PrefixSnapshot")
                .field("prefix_len", &self.prefix_len)
                .field("domain_id", &self.domain_id)
                .field("approx_bytes", &self.approx_bytes())
                .field("zeroized", &self.zeroized)
                .finish()
        }
    }

    impl Gemma4PrefixSnapshot {
        #[must_use]
        pub const fn prefix_len(&self) -> usize {
            self.prefix_len
        }
        #[must_use]
        pub const fn domain_id(&self) -> u64 {
            self.domain_id
        }
        #[must_use]
        pub const fn approx_bytes(&self) -> usize {
            self.bytes[0]
                .saturating_mul(2)
                .saturating_add(self.bytes[1].saturating_mul(2))
        }
        #[must_use]
        pub const fn can_partial_restore(&self, target_len: usize, swa_kv_cap: usize) -> bool {
            !self.zeroized
                && target_len > 0
                && target_len <= self.prefix_len
                && (target_len == self.prefix_len
                    || swa_kv_cap == 0
                    || self.prefix_len <= swa_kv_cap)
        }
        pub fn zeroize_now(&mut self) {
            if self.zeroized {
                return;
            }
            for (idx, b) in self.bufs.iter().enumerate() {
                if let Some(buf) = b {
                    zero_buf(buf, self.bytes[idx / 2]);
                }
            }
            self.zeroized = true;
        }
    }

    impl Drop for Gemma4PrefixSnapshot {
        fn drop(&mut self) {
            self.zeroize_now();
        }
    }

    /// Lightweight handle holding `Arc<Gemma4SharedWeights>` so new concurrent inference slots
    /// can be spawned on demand even while existing slots are executing on other threads.
    #[derive(Clone)]
    pub struct Gemma4SlotFactory {
        shared: Arc<Gemma4SharedWeights>,
    }

    impl Gemma4SlotFactory {
        /// Allocates a new independent `MetalResidentGemma4Session` sharing all immutable GPU
        /// weights and compiled pipelines zero-copy (private KV cache, scratch, and queue only).
        pub fn create_slot(&self) -> Result<MetalResidentGemma4Session, String> {
            let queue = self
                .shared
                .device
                .newCommandQueue()
                .ok_or_else(|| "MTLDevice::newCommandQueue returned nil".to_string())?;
            let (kv_caches, scratch, swa_kv_cap, global_kv_cap, kv_bytes_total) =
                alloc_slot_state(&self.shared.device, &self.shared.config)?;
            Ok(MetalResidentGemma4Session {
                shared: Arc::clone(&self.shared),
                queue,
                kv_caches,
                scratch,
                swa_kv_cap,
                global_kv_cap,
                seq_pos: 0,
                kv_bytes_total,
            })
        }
    }

    /// Single-command-buffer GPU-resident Gemma 4 inference session slot on Apple Silicon Metal.
    /// Multiple slots created via [`Self::clone_shared_slot`] share all immutable GPU weights
    /// zero-copy while running concurrently on independent `MTLCommandQueue`s and KV caches.
    pub struct MetalResidentGemma4Session {
        pub(super) shared: Arc<Gemma4SharedWeights>,
        pub(super) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        pub(super) kv_caches: Vec<GpuKv>,
        pub(super) scratch: ScratchBufs,
        pub(super) swa_kv_cap: usize,
        pub(super) global_kv_cap: usize,
        pub(super) seq_pos: usize,
        kv_bytes_total: usize,
    }

    // SAFETY: Each session slot has exclusive mutable ownership of its own queue, KV caches,
    // and scratch buffers while sharing immutable read-only `Arc<Gemma4SharedWeights>`.
    unsafe impl Send for MetalResidentGemma4Session {}

    impl MetalResidentGemma4Session {
        pub fn new(upload: Gemma4ModelUpload) -> Result<Self, String> {
            validate_gemma4_upload(&upload)?;
            let device = MTLCreateSystemDefaultDevice()
                .ok_or_else(|| "MTLCreateSystemDefaultDevice returned nil".to_string())?;
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| "MTLDevice::newCommandQueue returned nil".to_string())?;
            let base_lib = compile_library(&device, msl_gemma4_kernels())
                .map_err(|e| format!("compile Gemma4 base MSL: {e}"))?;
            let fast_lib = compile_with_optional_metal4_nax(&device, MSL_GEMMA4_FAST_KERNELS)
                .map_err(|e| format!("compile Gemma4 fast MSL: {e}"))?;
            let kq_lib = compile_with_optional_metal4_nax(&device, MSL_KQUANT_FAST_KERNELS)
                .map_err(|e| format!("compile K-Quant fast MSL: {e}"))?;
            let psos = build_psos(&device, &base_lib, &fast_lib, &kq_lib)?;

            let c = upload.config;
            let mut weight_bytes = 0_usize;
            let token_embd = up_mat(&device, &upload.token_embd)?;
            weight_bytes += token_embd.byte_len;
            let output_head = up_mat_opt(&device, upload.output_head.as_ref(), &mut weight_bytes)?;
            let output_norm = up_f32(&device, &upload.output_norm)?;
            let per_layer_model_proj = up_mat_opt(
                &device,
                upload.per_layer_model_proj.as_ref(),
                &mut weight_bytes,
            )?;
            let per_layer_proj_norm = up_f32_opt(&device, upload.per_layer_proj_norm.as_ref())?;

            let inv_swa = compute_gemma4_inv_freqs_f32(
                c.head_dim_swa,
                c.rope_freq_base_swa,
                c.max_seq_len,
                None,
                false,
            );
            let mut inv_glob = compute_gemma4_inv_freqs_f32(
                c.head_dim_global,
                c.rope_freq_base_global,
                c.max_seq_len,
                c.rope_freqs_global.as_deref(),
                true,
            );
            let rf_glob = c.arch_params.rope_scaling_factor_global;
            if rf_glob.is_finite() && rf_glob > 0.0 && (rf_glob - 1.0).abs() > f32::EPSILON {
                let sc = f64::from(rf_glob);
                for dst in &mut inv_glob {
                    *dst = (f64::from(*dst) / sc) as f32;
                }
            }
            let (inv_freqs_swa, inv_freqs_global) =
                (up_f32(&device, &inv_swa)?, up_f32(&device, &inv_glob)?);

            let mut layers = Vec::with_capacity(c.num_layers);
            for (l, lu) in upload.layers.iter().enumerate() {
                let is_swa = c.is_swa[l];
                let head_dim = if is_swa {
                    c.head_dim_swa
                } else {
                    c.head_dim_global
                };
                let mut up_m = |m: &Gemma4QuantMatrixUpload| -> Result<GpuMat, String> {
                    let g = up_mat(&device, m)?;
                    weight_bytes += g.byte_len;
                    Ok(g)
                };
                let (wq, wo) = (up_m(&lu.wq)?, up_m(&lu.wo)?);
                let (ffn_gate, ffn_up, ffn_down) =
                    (up_m(&lu.ffn_gate)?, up_m(&lu.ffn_up)?, up_m(&lu.ffn_down)?);
                layers.push(GpuLayer {
                    is_swa,
                    head_dim,
                    kv_source: c.kv_source[l],
                    attn_norm: up_f32(&device, &lu.attn_norm)?,
                    wq,
                    wk: up_mat_opt(&device, lu.wk.as_ref(), &mut weight_bytes)?,
                    wv: up_mat_opt(&device, lu.wv.as_ref(), &mut weight_bytes)?,
                    wo,
                    attn_q_norm: up_f32(&device, &lu.attn_q_norm)?,
                    attn_k_norm: up_f32_opt(&device, lu.attn_k_norm.as_ref())?,
                    post_attention_norm: up_f32(&device, &lu.post_attention_norm)?,
                    ffn_norm: up_f32(&device, &lu.ffn_norm)?,
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                    post_ffw_norm: up_f32(&device, &lu.post_ffw_norm)?,
                    inp_gate: up_mat_opt(&device, lu.inp_gate.as_ref(), &mut weight_bytes)?,
                    proj: up_mat_opt(&device, lu.proj.as_ref(), &mut weight_bytes)?,
                    post_norm: up_f32_opt(&device, lu.post_norm.as_ref())?,
                    layer_output_scale: lu.layer_output_scale,
                });
            }

            let (kv_caches, scratch, swa_kv_cap, global_kv_cap, kv_bytes_total) =
                alloc_slot_state(&device, &c)?;
            let shared = Arc::new(Gemma4SharedWeights {
                device,
                psos,
                config: c,
                token_embd,
                output_head,
                output_norm,
                per_layer_model_proj,
                per_layer_proj_norm,
                inv_freqs_swa,
                inv_freqs_global,
                layers,
                weight_bytes,
            });
            Ok(Self {
                shared,
                queue,
                kv_caches,
                scratch,
                swa_kv_cap,
                global_kv_cap,
                seq_pos: 0,
                kv_bytes_total,
            })
        }

        /// Returns a zero-overhead factory capable of creating additional concurrent slots sharing
        /// all immutable GPU weights and compiled pipelines.
        #[must_use]
        pub fn slot_factory(&self) -> Gemma4SlotFactory {
            Gemma4SlotFactory {
                shared: Arc::clone(&self.shared),
            }
        }

        /// Creates an independent concurrent inference slot sharing ALL read-only GPU weights
        /// and compiled Metal pipelines zero-copy (allocating only private KV caches, scratch
        /// workspace, and a dedicated `MTLCommandQueue`).
        pub fn clone_shared_slot(&self) -> Result<Self, String> {
            self.slot_factory().create_slot()
        }

        pub fn reset_state(&mut self) {
            for kv in &self.kv_caches {
                zero_buf(&kv.k, kv.kv_bytes);
                zero_buf(&kv.v, kv.kv_bytes);
            }
            self.seq_pos = 0;
        }

        #[must_use]
        pub const fn seq_pos(&self) -> usize {
            self.seq_pos
        }
        #[must_use]
        pub fn max_seq_len(&self) -> usize {
            self.shared.config.max_seq_len
        }
        #[must_use]
        pub const fn current_global_kv_cap(&self) -> usize {
            self.global_kv_cap
        }
        #[must_use]
        pub fn resident_bytes(&self) -> usize {
            self.shared.weight_bytes.saturating_add(self.kv_bytes_total)
        }
        #[must_use]
        pub const fn swa_kv_cap(&self) -> usize {
            self.swa_kv_cap
        }

        pub(super) fn run_enc<F: FnOnce(&AnyObject)>(
            &self,
            label: &str,
            is_blit: bool,
            concurrent: bool,
            f: F,
        ) -> Result<(), String> {
            let cmd = self
                .queue
                .commandBuffer()
                .ok_or_else(|| format!("commandBuffer nil during {label}"))?;
            // SAFETY: Valid MTLCommandBuffer; serial for M=1 decode (lowest barrier overhead),
            // concurrent (dispatch type 1) for M>1 prefill (overlaps independent Q/K/V & PLE).
            let enc: Option<Retained<AnyObject>> = unsafe {
                if is_blit {
                    msg_send![&*cmd, blitCommandEncoder]
                } else if concurrent {
                    msg_send![&*cmd, computeCommandEncoderWithDispatchType: 1_usize]
                } else {
                    msg_send![&*cmd, computeCommandEncoder]
                }
            };
            let enc = enc.ok_or_else(|| format!("commandEncoder nil during {label}"))?;
            f(&enc);
            // SAFETY: `enc` is an active MTLCommandEncoder.
            unsafe {
                let _: () = msg_send![&*enc, endEncoding];
            }
            cmd.commit();
            cmd.waitUntilCompleted();
            check_command_buffer_status(&cmd).map_err(|e| format!("{label}: {e}"))
        }

        pub(super) fn ensure_global_kv_capacity(&mut self, needed: usize) -> Result<(), String> {
            if needed <= self.global_kv_cap {
                return Ok(());
            }
            let c = &self.shared.config;
            let new_cap = next_growing_kv_capacity(self.global_kv_cap, needed, c.max_seq_len)
                .map_err(|e| format!("grow Global KV: {e}"))?;
            let (old_cap, n_kvh, hd) = (self.global_kv_cap, c.num_kv_heads, c.head_dim_global);
            let new_bytes = n_kvh
                .checked_mul(new_cap)
                .and_then(|v| v.checked_mul(hd))
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| "grown Global KV overflow".to_string())?;
            let mut reps = Vec::new();
            for (l, kv) in self.kv_caches.iter().enumerate() {
                if !kv.is_swa {
                    reps.push((
                        l,
                        alloc_zeroed(&self.shared.device, new_bytes)?,
                        alloc_zeroed(&self.shared.device, new_bytes)?,
                    ));
                }
            }
            if self.seq_pos > 0 && !reps.is_empty() {
                let copy_bytes = self.seq_pos * hd * 2;
                let kvs = &self.kv_caches;
                self.run_enc("KV growth", true, false, |blit| {
                    for (l, nk, nv) in &reps {
                        for kvh in 0..n_kvh {
                            let (so, do_) = (kvh * old_cap * hd * 2, kvh * new_cap * hd * 2);
                            blit_copy(blit, &kvs[*l].k, so, nk, do_, copy_bytes);
                            blit_copy(blit, &kvs[*l].v, so, nv, do_, copy_bytes);
                        }
                    }
                })?;
            }
            for (l, nk, nv) in reps {
                let old_bytes = self.kv_caches[l].kv_bytes;
                self.kv_bytes_total = self
                    .kv_bytes_total
                    .saturating_sub(old_bytes * 2)
                    .saturating_add(new_bytes * 2);
                self.kv_caches[l].k = nk;
                self.kv_caches[l].v = nv;
                self.kv_caches[l].kv_bytes = new_bytes;
            }
            self.global_kv_cap = new_cap;
            Ok(())
        }

        fn ensure_segment_bufs(&mut self, n_toks: usize, ple_elems: usize) -> Result<(), String> {
            if n_toks > self.scratch.seg_token_cap {
                let cap = n_toks.next_power_of_two().max(64);
                self.scratch.seg_token_ids = alloc_zeroed(&self.shared.device, cap * 4)?;
                self.scratch.seg_token_cap = cap;
            }
            if ple_elems > self.scratch.seg_ple_cap {
                let cap = ple_elems.next_power_of_two().max(64);
                self.scratch.seg_ple_tok = alloc_zeroed(&self.shared.device, cap * 4)?;
                self.scratch.seg_ple_cap = cap;
            }
            Ok(())
        }

        pub(super) fn enc_gemv(
            &self,
            enc: &AnyObject,
            x: Buf<'_>,
            mat: &GpuMat,
            out: Buf<'_>,
            od: Option<usize>,
            m: usize,
        ) {
            let psos = &self.shared.psos;
            let od = od.unwrap_or(mat.out_dim);
            let blocks = mat.kind.blocks_per_row(mat.in_dim);
            if m == 1 {
                let p = [mat.in_dim as u32, od as u32, blocks as u32, 1_u32];
                match mat.kind {
                    Gemma4QuantKind::Q4_0 if mat.in_dim % 32 == 0 => {
                        dispatch(
                            enc,
                            &psos.gemv_q4_0_fast,
                            &[x, &*mat.buf, out],
                            Some(&p),
                            sz(od.div_ceil(4), 1),
                            sz(32, 2),
                        );
                        return;
                    }
                    Gemma4QuantKind::Q4K if mat.in_dim % 256 == 0 => {
                        dispatch(
                            enc,
                            &psos.kq.gemv_q4_k_fast,
                            &[x, &*mat.buf, out],
                            Some(&p),
                            sz(od.div_ceil(4), 1),
                            sz(32, 2),
                        );
                        return;
                    }
                    Gemma4QuantKind::Q5K if mat.in_dim % 256 == 0 => {
                        dispatch(
                            enc,
                            &psos.kq.gemv_q5_k_fast,
                            &[x, &*mat.buf, out],
                            Some(&p),
                            sz(od.div_ceil(4), 1),
                            sz(32, 2),
                        );
                        return;
                    }
                    Gemma4QuantKind::Q6K if mat.in_dim % 256 == 0 => {
                        dispatch(
                            enc,
                            &psos.kq.gemv_q6_k_fast,
                            &[x, &*mat.buf, out],
                            Some(&p),
                            sz(od.div_ceil(4), 1),
                            sz(32, 2),
                        );
                        return;
                    }
                    Gemma4QuantKind::Q8_0 if mat.in_dim % 32 == 0 => {
                        dispatch(
                            enc,
                            &psos.kq.gemv_q8_0_fast,
                            &[x, &*mat.buf, out],
                            Some(&p),
                            sz(od.div_ceil(4), 1),
                            sz(32, 2),
                        );
                        return;
                    }
                    Gemma4QuantKind::F16 if mat.in_dim % 4 == 0 => {
                        dispatch(
                            enc,
                            &psos.gemv_f16_fast,
                            &[x, &*mat.buf, out],
                            Some(&p),
                            sz(od.div_ceil(8), 1),
                            sz(32, 2),
                        );
                        return;
                    }
                    _ => {
                        dispatch(
                            enc,
                            &psos.gemv[mat.kind as usize],
                            &[x, &*mat.buf, out],
                            Some(&p),
                            sz(od.div_ceil(4), 1),
                            sz(32, 2),
                        );
                        return;
                    }
                }
            }

            // Dual-path Metal 4 NAX / simdgroup_half8x8 batched GEMM for K-Quants (m >= 4) and
            // Q4_0/Q8_0/F16/F32 (m >= GEMM_NAX_MIN_M).
            if m >= 4 && mat.in_dim % 256 == 0 {
                let p = [mat.in_dim as u32, od as u32, blocks as u32, m as u32];
                let kq_pair = match mat.kind {
                    Gemma4QuantKind::Q4K => Some((&psos.kq.gemm32_q4_k, &psos.kq.gemm64_q4_k)),
                    Gemma4QuantKind::Q5K => Some((&psos.kq.gemm32_q5_k, &psos.kq.gemm64_q5_k)),
                    Gemma4QuantKind::Q6K => Some((&psos.kq.gemm32_q6_k, &psos.kq.gemm64_q6_k)),
                    _ => None,
                };
                if let Some((pso32, pso64)) = kq_pair {
                    if m <= 32 || (od <= 4096 && m <= 96) {
                        dispatch(
                            enc,
                            pso32,
                            &[x, &*mat.buf, out],
                            Some(&p),
                            sz(od.div_ceil(32), m.div_ceil(32)),
                            sz(128, 1),
                        );
                    } else {
                        dispatch(
                            enc,
                            pso64,
                            &[x, &*mat.buf, out],
                            Some(&p),
                            sz(od.div_ceil(32), m.div_ceil(64)),
                            sz(128, 1),
                        );
                    }
                    return;
                }
            }

            if m >= GEMM_NAX_MIN_M && mat.in_dim % 4 == 0 {
                let p = [mat.in_dim as u32, od as u32, blocks as u32, m as u32];
                if mat.kind == Gemma4QuantKind::Q4_0 && mat.in_dim % 32 == 0 {
                    // Compact 32x32x32 (4 KB SRAM) beats 64x64x32 by 1.4-2.0x on narrow-N /
                    // medium-M matrices (ffn_down, wo, wq, wk, wv, inp_gate, proj)!
                    if od <= 4096 || m <= 64 {
                        dispatch(
                            enc,
                            &psos.gemm32_q4_0,
                            &[x, &*mat.buf, out],
                            Some(&p),
                            sz(od.div_ceil(32), m.div_ceil(32)),
                            sz(128, 1),
                        );
                    } else {
                        dispatch(
                            enc,
                            &psos.gemm64_q4_0,
                            &[x, &*mat.buf, out],
                            Some(&p),
                            sz(od.div_ceil(64), m.div_ceil(64)),
                            sz(128, 1),
                        );
                    }
                    return;
                }
                if mat.kind == Gemma4QuantKind::Q8_0 && mat.in_dim % 32 == 0 {
                    if od <= 4096 || m <= 64 {
                        dispatch(
                            enc,
                            &psos.kq.gemm32_q8_0,
                            &[x, &*mat.buf, out],
                            Some(&p),
                            sz(od.div_ceil(32), m.div_ceil(32)),
                            sz(128, 1),
                        );
                    } else {
                        dispatch(
                            enc,
                            &psos.gemm64_q8_0,
                            &[x, &*mat.buf, out],
                            Some(&p),
                            sz(od.div_ceil(64), m.div_ceil(64)),
                            sz(128, 1),
                        );
                    }
                    return;
                }
                let pso_opt = match mat.kind {
                    Gemma4QuantKind::F16 => Some(&psos.gemm64_f16),
                    Gemma4QuantKind::F32 => Some(&psos.gemm64_f32),
                    _ => None,
                };
                if let Some(pso) = pso_opt {
                    dispatch(
                        enc,
                        pso,
                        &[x, &*mat.buf, out],
                        Some(&p),
                        sz(od.div_ceil(64), m.div_ceil(64)),
                        sz(128, 1),
                    );
                    return;
                }
            }

            // Fallback for m in 2..=7 or K-quant (Q4_K/Q5_K/Q6_K): sub-chunk by 8 tokens so
            // gemm_m's 8-token register accumulator is always respected.
            let pso = &psos.gemm_m[mat.kind as usize];
            let gw = od.div_ceil(2);
            let mut mo = 0_usize;
            while mo < m {
                let cm = (m - mo).min(8);
                let p = [mat.in_dim as u32, od as u32, blocks as u32, cm as u32];
                dispatch_off(
                    enc,
                    pso,
                    &[(x, mo * mat.in_dim * 4), (&*mat.buf, 0), (out, mo * od * 4)],
                    Some(&p),
                    sz(gw, 1),
                    sz(32, 2),
                );
                mo += cm;
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn enc_ffn_geglu(
            &self,
            enc: &AnyObject,
            x: Buf<'_>,
            gate: &GpuMat,
            up: &GpuMat,
            out: Buf<'_>,
            m: usize,
            concurrent: bool,
        ) {
            let psos = &self.shared.psos;
            let swiglu = self.shared.config.arch_params.use_swiglu;
            let swiglu_bit = if swiglu { 0x8000_0000_u32 } else { 0_u32 };
            let blocks = gate.kind.blocks_per_row(gate.in_dim);
            let p = [
                gate.in_dim as u32,
                gate.out_dim as u32,
                blocks as u32,
                (m as u32) | swiglu_bit,
            ];
            if m == 1
                && gate.kind == Gemma4QuantKind::Q4_0
                && up.kind == Gemma4QuantKind::Q4_0
                && gate.in_dim % 32 == 0
            {
                dispatch(
                    enc,
                    &psos.ffn_geglu_q4_0_fast,
                    &[x, &*gate.buf, &*up.buf, out],
                    Some(&p),
                    sz(gate.out_dim.div_ceil(2), 1),
                    sz(32, 2),
                );
                return;
            }
            if m == 1
                && gate.kind == Gemma4QuantKind::Q4K
                && up.kind == Gemma4QuantKind::Q4K
                && gate.in_dim % 256 == 0
            {
                dispatch(
                    enc,
                    &psos.kq.ffn_geglu_q4_k_fast,
                    &[x, &*gate.buf, &*up.buf, out],
                    Some(&p),
                    sz(gate.out_dim.div_ceil(2), 1),
                    sz(32, 2),
                );
                return;
            }
            if m == 1 && gate.kind == up.kind {
                dispatch(
                    enc,
                    &psos.ffn_geglu[gate.kind as usize],
                    &[x, &*gate.buf, &*up.buf, out],
                    Some(&p),
                    sz(gate.out_dim.div_ceil(2), 1),
                    sz(32, 2),
                );
            } else if m >= GEMM_NAX_MIN_M
                && gate.kind == Gemma4QuantKind::Q4_0
                && up.kind == Gemma4QuantKind::Q4_0
                && gate.in_dim % 32 == 0
            {
                dispatch(
                    enc,
                    &psos.ffn_geglu_gemm64_q4_0,
                    &[x, &*gate.buf, &*up.buf, out],
                    Some(&p),
                    sz(gate.out_dim.div_ceil(32), m.div_ceil(64)),
                    sz(128, 1),
                );
            } else if m >= 4
                && gate.kind == Gemma4QuantKind::Q4K
                && up.kind == Gemma4QuantKind::Q4K
                && gate.in_dim % 256 == 0
            {
                if m <= 32 {
                    dispatch(
                        enc,
                        &psos.kq.ffn_geglu_gemm32_q4_k,
                        &[x, &*gate.buf, &*up.buf, out],
                        Some(&p),
                        sz(gate.out_dim.div_ceil(32), m.div_ceil(32)),
                        sz(128, 1),
                    );
                } else {
                    dispatch(
                        enc,
                        &psos.kq.ffn_geglu_gemm64_q4_k,
                        &[x, &*gate.buf, &*up.buf, out],
                        Some(&p),
                        sz(gate.out_dim.div_ceil(32), m.div_ceil(64)),
                        sz(128, 1),
                    );
                }
            } else if m > 1
                && m <= 8
                && gate.kind == Gemma4QuantKind::Q4_0
                && up.kind == Gemma4QuantKind::Q4_0
            {
                dispatch(
                    enc,
                    &psos.ffn_geglu_m_q4_0,
                    &[x, &*gate.buf, &*up.buf, out],
                    Some(&p),
                    sz(gate.out_dim.div_ceil(2), 1),
                    sz(32, 2),
                );
            } else {
                self.enc_gemv(enc, x, gate, out, None, m);
                self.enc_gemv(enc, x, up, &self.scratch.ffn_up_tmp, None, m);
                maybe_barrier(enc, concurrent);
                let total = m * gate.out_dim;
                let vp = [total as u32, u32::from(swiglu), 0, 0];
                let bufs: [Buf<'_>; 2] = [out, &*self.scratch.ffn_up_tmp];
                k1(
                    enc,
                    &psos.geglu_mul,
                    &bufs,
                    &vp,
                    (total.div_ceil(256), 1),
                    256,
                );
            }
        }

        pub(super) fn enc_norm(
            &self,
            enc: &AnyObject,
            x: Buf<'_>,
            w: Buf<'_>,
            out: Buf<'_>,
            m: usize,
        ) {
            let c = &self.shared.config;
            let p = [
                c.hidden_dim as u32,
                m as u32,
                c.rms_eps.to_bits(),
                1.0_f32.to_bits(),
            ];
            k1(
                enc,
                &self.shared.psos.rmsnorm_fast,
                &[x, w, out],
                &p,
                (m, 1),
                256,
            );
        }

        pub(super) fn enc_res_add(
            &self,
            enc: &AnyObject,
            w: Buf<'_>,
            m: usize,
            sc: f32,
            use_norm: bool,
        ) {
            let c = &self.shared.config;
            let eps = if use_norm { c.rms_eps } else { -1.0_f32 };
            let p = [c.hidden_dim as u32, m as u32, eps.to_bits(), sc.to_bits()];
            let bufs: [Buf<'_>; 3] = [&*self.scratch.h, &*self.scratch.branch, w];
            k1(
                enc,
                &self.shared.psos.res_add_scale_fast,
                &bufs,
                &p,
                (m, 1),
                256,
            );
        }

        pub(super) fn enc_res_add_next_norm(
            &self,
            enc: &AnyObject,
            post_w: Buf<'_>,
            next_w: Buf<'_>,
            m: usize,
            sc: f32,
            use_post_norm: bool,
        ) {
            let c = &self.shared.config;
            let post_eps = if use_post_norm { c.rms_eps } else { -1.0_f32 };
            let p = [
                c.hidden_dim as u32,
                m as u32,
                post_eps.to_bits(),
                sc.to_bits(),
                c.rms_eps.to_bits(),
                0_u32,
                0_u32,
                0_u32,
            ];
            let bufs: [Buf<'_>; 5] = [
                &*self.scratch.h,
                &*self.scratch.branch,
                post_w,
                next_w,
                &*self.scratch.x_norm,
            ];
            k1(
                enc,
                &self.shared.psos.res_add_next_norm_fast,
                &bufs,
                &p,
                (m, 1),
                256,
            );
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_forward_layers_at(
            &self,
            enc: &AnyObject,
            start_pos: usize,
            m: usize,
            active_layers: usize,
            compute_final_norm: bool,
            concurrent: bool,
            tok_buf: Buf<'_>,
            tok_off: usize,
            ple_buf: Buf<'_>,
            ple_off: usize,
        ) {
            let sh = &*self.shared;
            let (c, s, p) = (&sh.config, &self.scratch, &sh.psos);
            let emb_p = [
                c.hidden_dim as u32,
                sh.token_embd.kind.blocks_per_row(c.hidden_dim) as u32,
                m as u32,
                c.arch_params.effective_embed_scale(c.hidden_dim).to_bits(),
            ];
            dispatch_off(
                enc,
                &p.embed[sh.token_embd.kind as usize],
                &[(&*sh.token_embd.buf, 0), (tok_buf, tok_off), (&*s.h, 0)],
                Some(&emb_p),
                sz(c.hidden_dim.div_ceil(256), m),
                sz(256, 1),
            );
            maybe_barrier(enc, concurrent);

            self.enc_norm(enc, &s.h, &sh.layers[0].attn_norm, &s.x_norm, m);
            let need_ple = c.ple_dim > 0 && (compute_final_norm || active_layers > 1);
            if need_ple {
                if let Some(ref proj) = sh.per_layer_model_proj {
                    let act_ple = active_layers * c.ple_dim;
                    self.enc_gemv(enc, &s.h, proj, &s.ple_proj, Some(act_ple), m);
                }
            }
            maybe_barrier(enc, concurrent);

            if need_ple {
                if let Some(ref pn) = sh.per_layer_proj_norm {
                    let is2 = core::f32::consts::FRAC_1_SQRT_2;
                    let ple_p = [
                        active_layers as u32,
                        c.ple_dim as u32,
                        m as u32,
                        (c.rms_eps * c.hidden_dim as f32).to_bits(),
                        is2.to_bits(),
                        ((c.ple_dim as f32).sqrt() * is2).to_bits(),
                        0,
                        0,
                    ];
                    dispatch_off(
                        enc,
                        &p.ple_norm_add_fast,
                        &[
                            (&*s.ple_proj, 0),
                            (ple_buf, ple_off),
                            (&**pn, 0),
                            (&*s.inp_ple, 0),
                        ],
                        Some(&ple_p),
                        sz(active_layers, m),
                        sz(256, 1),
                    );
                }
            }

            let gqa = c.num_q_heads / c.num_kv_heads;
            let use_post = c.arch_params.use_post_norms;

            for l in 0..active_layers {
                let ly = &sh.layers[l];
                let owns_kv = l < c.n_layer_kv;
                let last_prefill_kv_only = !compute_final_norm && (l + 1 == active_layers);
                let kv = &self.kv_caches[if owns_kv { l } else { ly.kv_source }];
                let kv_cap = if ly.is_swa {
                    self.swa_kv_cap
                } else {
                    self.global_kv_cap
                };
                let inv_f: Buf<'_> = if ly.is_swa {
                    &*sh.inv_freqs_swa
                } else {
                    &*sh.inv_freqs_global
                };

                if last_prefill_kv_only {
                    if owns_kv {
                        if let Some(ref wk) = ly.wk {
                            self.enc_gemv(enc, &s.x_norm, wk, &s.k_cur, None, m);
                        }
                        if let Some(ref wv) = ly.wv {
                            self.enc_gemv(enc, &s.x_norm, wv, &s.v_cur, None, m);
                        }
                    }
                } else if m == 1
                    && owns_kv
                    && ly.wq.kind == Gemma4QuantKind::Q4_0
                    && ly.wq.in_dim % 32 == 0
                    && ly.wq.out_dim % 4 == 0
                    && ly
                        .wk
                        .as_ref()
                        .is_some_and(|k| k.kind == Gemma4QuantKind::Q4_0 && k.out_dim % 4 == 0)
                    && ly
                        .wv
                        .as_ref()
                        .is_some_and(|v| v.kind == Gemma4QuantKind::Q4_0 && v.out_dim % 4 == 0)
                {
                    if let (Some(wk), Some(wv)) = (&ly.wk, &ly.wv) {
                        let qkv_gp = [
                            ly.wq.in_dim as u32,
                            ly.wq.out_dim as u32,
                            wk.out_dim as u32,
                            (ly.wq.in_dim / 32) as u32,
                        ];
                        let total_rows = ly.wq.out_dim + 2 * wk.out_dim;
                        dispatch(
                            enc,
                            &p.qkv_gemv_q4_0,
                            &[
                                &*s.x_norm,
                                &*ly.wq.buf,
                                &*wk.buf,
                                &*wv.buf,
                                &*s.q_cur,
                                &*s.k_cur,
                                &*s.v_cur,
                            ],
                            Some(&qkv_gp),
                            sz(total_rows.div_ceil(4), 1),
                            sz(32, 2),
                        );
                    }
                } else if m == 1
                    && owns_kv
                    && ly.wq.kind == Gemma4QuantKind::Q4K
                    && ly.wq.in_dim % 256 == 0
                    && ly.wq.out_dim % 4 == 0
                    && ly
                        .wk
                        .as_ref()
                        .is_some_and(|k| k.kind == Gemma4QuantKind::Q4K && k.out_dim % 4 == 0)
                    && ly.wv.as_ref().is_some_and(|v| {
                        matches!(v.kind, Gemma4QuantKind::Q4K | Gemma4QuantKind::Q6K)
                            && v.out_dim % 4 == 0
                    })
                {
                    if let (Some(wk), Some(wv)) = (&ly.wk, &ly.wv) {
                        let qkv_gp = [
                            ly.wq.in_dim as u32,
                            ly.wq.out_dim as u32,
                            wk.out_dim as u32,
                            (ly.wq.in_dim / 256) as u32,
                            u32::from(wv.kind == Gemma4QuantKind::Q6K),
                            0_u32,
                            0_u32,
                            0_u32,
                        ];
                        let total_rows = ly.wq.out_dim + 2 * wk.out_dim;
                        dispatch(
                            enc,
                            &p.kq.qkv_gemv_q4k_mixed,
                            &[
                                &*s.x_norm,
                                &*ly.wq.buf,
                                &*wk.buf,
                                &*wv.buf,
                                &*s.q_cur,
                                &*s.k_cur,
                                &*s.v_cur,
                            ],
                            Some(&qkv_gp),
                            sz(total_rows.div_ceil(4), 1),
                            sz(32, 2),
                        );
                    }
                } else {
                    self.enc_gemv(enc, &s.x_norm, &ly.wq, &s.q_cur, None, m);
                    if owns_kv {
                        if let Some(ref wk) = ly.wk {
                            self.enc_gemv(enc, &s.x_norm, wk, &s.k_cur, None, m);
                        }
                        if let Some(ref wv) = ly.wv {
                            self.enc_gemv(enc, &s.x_norm, wv, &s.v_cur, None, m);
                        }
                    }
                }
                maybe_barrier(enc, concurrent);

                let v_in: Buf<'_> = if ly.wv.is_some() {
                    &*s.v_cur
                } else {
                    &*s.k_cur
                };
                let kn: Buf<'_> = ly.attn_k_norm.as_deref().unwrap_or(&*ly.attn_q_norm);
                let win = c.sliding_window.max(1) as u32;
                let qkv_p = [
                    c.num_q_heads as u32,
                    c.num_kv_heads as u32,
                    ly.head_dim as u32,
                    start_pos as u32,
                    kv_cap as u32,
                    u32::from(ly.is_swa),
                    win,
                    u32::from(owns_kv),
                    m as u32,
                    c.rms_eps.to_bits(),
                    c.arch_params.qkv_rope_flags(),
                    0,
                ];
                let tg_h = c.num_q_heads + if owns_kv { c.num_kv_heads } else { 0 };
                let bq: [Buf<'_>; 9] = [
                    &*s.q_cur,
                    &*s.k_cur,
                    v_in,
                    &*ly.attn_q_norm,
                    kn,
                    inv_f,
                    &*s.q_rot,
                    &*kv.k,
                    &*kv.v,
                ];
                k1(
                    enc,
                    &p.qkv_norm_rope_kv_store_fast,
                    &bq,
                    &qkv_p,
                    (tg_h, m),
                    256,
                );
                maybe_barrier(enc, concurrent);

                if last_prefill_kv_only {
                    break;
                }

                let seq_count = if ly.is_swa && start_pos + 1 > c.sliding_window {
                    c.sliding_window
                } else {
                    start_pos + 1
                };
                let grouped_splitkv = m == 1
                    && seq_count >= SPLITKV_THRESHOLD
                    && (ly.head_dim & 3) == 0
                    && ly.head_dim <= 512
                    && gqa <= 8;
                let legacy_splitkv = !grouped_splitkv
                    && m == 1
                    && !ly.is_swa
                    && start_pos >= 1024
                    && (ly.head_dim & 3) == 0
                    && ly.head_dim <= 512;
                let n_sp = if grouped_splitkv {
                    let target_tgs = if seq_count <= 1024 {
                        40_usize
                    } else {
                        64_usize
                    };
                    let desired = target_tgs.div_ceil(c.num_kv_heads);
                    desired
                        .min((seq_count / 16).max(2))
                        .clamp(2, SPLITKV_MAX_SPLITS)
                } else if legacy_splitkv {
                    ((start_pos + 1) / 256).clamp(4, 32)
                } else {
                    1
                };
                let mut ap = qkv_p;
                ap[7] = m as u32;
                ap[8] = n_sp as u32;
                ap[9] = c.arch_params.attn_scale.to_bits();
                ap[10] = 0;

                if grouped_splitkv {
                    let b1: [Buf<'_>; 6] = [
                        &*s.q_rot,
                        &*kv.k,
                        &*kv.v,
                        &*s.split_m,
                        &*s.split_l,
                        &*s.split_o,
                    ];
                    k1(
                        enc,
                        &p.attn_grouped_splitkv_s1,
                        &b1,
                        &ap,
                        (c.num_kv_heads, n_sp),
                        32 * gqa,
                    );
                    maybe_barrier(enc, concurrent);
                    let b2: [Buf<'_>; 4] = [&*s.split_m, &*s.split_l, &*s.split_o, &*s.attn_ctx];
                    k1(
                        enc,
                        &p.attn_splitkv_reduce_fast,
                        &b2,
                        &ap,
                        (c.num_q_heads, 1),
                        128,
                    );
                } else if legacy_splitkv {
                    let b1: [Buf<'_>; 6] = [
                        &*s.q_rot,
                        &*kv.k,
                        &*kv.v,
                        &*s.split_m,
                        &*s.split_l,
                        &*s.split_o,
                    ];
                    k1(
                        enc,
                        &p.attn_splitkv_stage1,
                        &b1,
                        &ap,
                        (c.num_q_heads, n_sp),
                        128,
                    );
                    maybe_barrier(enc, concurrent);
                    let b2: [Buf<'_>; 4] = [&*s.split_m, &*s.split_l, &*s.split_o, &*s.attn_ctx];
                    k1(
                        enc,
                        &p.attn_splitkv_reduce,
                        &b2,
                        &ap,
                        (c.num_q_heads, 1),
                        256,
                    );
                } else if m > 1 && (ly.head_dim & 3) == 0 && ly.head_dim <= 512 && gqa <= 8 {
                    let ba: [Buf<'_>; 4] = [&*s.q_rot, &*kv.k, &*kv.v, &*s.attn_ctx];
                    if ly.head_dim <= 256 {
                        k1(
                            enc,
                            &p.attn_flash_prefill_hd256,
                            &ba,
                            &ap,
                            (c.num_kv_heads, m.div_ceil(4)),
                            32 * gqa,
                        );
                    } else {
                        k1(
                            enc,
                            &p.attn_flash_prefill_hd512,
                            &ba,
                            &ap,
                            (c.num_kv_heads, m.div_ceil(2)),
                            32 * gqa,
                        );
                    }
                } else {
                    let ba: [Buf<'_>; 4] = [&*s.q_rot, &*kv.k, &*kv.v, &*s.attn_ctx];
                    k1(enc, &p.attn_decode, &ba, &ap, (c.num_q_heads, m), 128);
                }
                maybe_barrier(enc, concurrent);

                self.enc_gemv(enc, &s.attn_ctx, &ly.wo, &s.branch, None, m);
                maybe_barrier(enc, concurrent);

                self.enc_res_add_next_norm(
                    enc,
                    &ly.post_attention_norm,
                    &ly.ffn_norm,
                    m,
                    1.0,
                    use_post,
                );
                maybe_barrier(enc, concurrent);

                self.enc_ffn_geglu(
                    enc,
                    &s.x_norm,
                    &ly.ffn_gate,
                    &ly.ffn_up,
                    &s.ffn_mid,
                    m,
                    concurrent,
                );
                maybe_barrier(enc, concurrent);

                self.enc_gemv(enc, &s.ffn_mid, &ly.ffn_down, &s.branch, None, m);
                maybe_barrier(enc, concurrent);

                let has_ple = c.ple_dim > 0
                    && ly.inp_gate.is_some()
                    && ly.proj.is_some()
                    && ly.post_norm.is_some();
                let next_norm_w: Option<Buf<'_>> = if l + 1 < active_layers {
                    Some(&*sh.layers[l + 1].attn_norm)
                } else if compute_final_norm {
                    Some(&*sh.output_norm)
                } else {
                    None
                };

                if has_ple {
                    self.enc_res_add(enc, &ly.post_ffw_norm, m, 1.0, use_post);
                    maybe_barrier(enc, concurrent);
                    if let (Some(ig), Some(pr), Some(pn)) = (&ly.inp_gate, &ly.proj, &ly.post_norm)
                    {
                        if m == 1 && ig.kind == Gemma4QuantKind::Q4_0 && ig.in_dim % 32 == 0 {
                            let pg_p = [
                                ig.in_dim as u32,
                                c.ple_dim as u32,
                                (ig.in_dim / 32) as u32,
                                (l * c.ple_dim) as u32,
                            ];
                            dispatch(
                                enc,
                                &p.ple_gate_mul_q4_0,
                                &[&*s.h, &*ig.buf, &*s.inp_ple, &*s.ple_gate],
                                Some(&pg_p),
                                sz(c.ple_dim.div_ceil(4), 1),
                                sz(32, 2),
                            );
                        } else {
                            self.enc_gemv(enc, &s.h, ig, &s.ple_gate, None, m);
                            maybe_barrier(enc, concurrent);
                            let pg_p = [c.ple_dim as u32, active_layers as u32, l as u32, m as u32];
                            let bp: [Buf<'_>; 2] = [&*s.ple_gate, &*s.inp_ple];
                            k1(
                                enc,
                                &p.geglu_mul_ple,
                                &bp,
                                &pg_p,
                                (c.ple_dim.div_ceil(256), m),
                                256,
                            );
                        }
                        maybe_barrier(enc, concurrent);
                        self.enc_gemv(enc, &s.ple_gate, pr, &s.branch, None, m);
                        maybe_barrier(enc, concurrent);
                        if let Some(nw) = next_norm_w {
                            self.enc_res_add_next_norm(enc, pn, nw, m, ly.layer_output_scale, true);
                        } else {
                            self.enc_res_add(enc, pn, m, ly.layer_output_scale, true);
                        }
                        maybe_barrier(enc, concurrent);
                    }
                } else {
                    if let Some(nw) = next_norm_w {
                        self.enc_res_add_next_norm(
                            enc,
                            &ly.post_ffw_norm,
                            nw,
                            m,
                            ly.layer_output_scale,
                            use_post,
                        );
                    } else {
                        self.enc_res_add(
                            enc,
                            &ly.post_ffw_norm,
                            m,
                            ly.layer_output_scale,
                            use_post,
                        );
                    }
                    maybe_barrier(enc, concurrent);
                }
            }
        }

        pub fn prefill_tokens_batch(
            &mut self,
            token_ids: &[u32],
            ple_tok_rows: Option<&[f32]>,
        ) -> Result<(), String> {
            if token_ids.is_empty() {
                return Ok(());
            }
            if token_ids.len() > GEMMA4_MAX_PREFILL_BATCH {
                return Err(format!(
                    "prefill chunk {} > {GEMMA4_MAX_PREFILL_BATCH}",
                    token_ids.len()
                ));
            }
            let c = &self.shared.config;
            let m = token_ids.len();
            let vocab = c.vocab_size as u32;
            if let Some(&bad) = token_ids.iter().find(|&&t| t >= vocab) {
                return Err(format!("token_id {bad} >= vocab_size {vocab}"));
            }
            let needed = self.seq_pos + m;
            self.ensure_global_kv_capacity(needed)?;
            write_slice(&self.scratch.token_ids, 0, token_ids);

            let active = self.shared.config.n_layer_kv;
            if self.shared.config.ple_dim > 0 {
                let (full_s, act_s) = (
                    self.shared.config.num_layers * self.shared.config.ple_dim,
                    active * self.shared.config.ple_dim,
                );
                let rows =
                    ple_tok_rows.ok_or_else(|| "prefill requires ple_tok_rows".to_string())?;
                if rows.len() == m * full_s {
                    for i in 0..m {
                        write_slice(
                            &self.scratch.ple_tok,
                            i * act_s,
                            &rows[i * full_s..i * full_s + act_s],
                        );
                    }
                } else if rows.len() == m * act_s {
                    write_slice(&self.scratch.ple_tok, 0, rows);
                } else {
                    return Err(format!("ple_tok_rows len {} mismatch", rows.len()));
                }
            }
            let pos0 = self.seq_pos;
            let concurrent = m > 1;
            self.run_enc("prefill batch", false, concurrent, |enc| {
                self.encode_forward_layers_at(
                    enc,
                    pos0,
                    m,
                    active,
                    false,
                    concurrent,
                    &self.scratch.token_ids,
                    0,
                    &self.scratch.ple_tok,
                    0,
                );
            })?;
            self.seq_pos = needed;
            Ok(())
        }

        /// Prefills an arbitrary-length prompt segment in ONE single `MTLCommandBuffer` by
        /// internally chunking into `GEMMA4_MAX_PREFILL_BATCH`-token (`256`-token) tiles with
        /// zero intermediate CPU-GPU synchronization bubbles.
        pub fn prefill_tokens_segment(
            &mut self,
            token_ids: &[u32],
            ple_tok_rows: Option<&[f32]>,
        ) -> Result<(), String> {
            if token_ids.is_empty() {
                return Ok(());
            }
            if token_ids.len() <= GEMMA4_MAX_PREFILL_BATCH {
                return self.prefill_tokens_batch(token_ids, ple_tok_rows);
            }
            let n = token_ids.len();
            let vocab = self.shared.config.vocab_size as u32;
            if let Some(&bad) = token_ids.iter().find(|&&t| t >= vocab) {
                return Err(format!("token_id {bad} >= vocab_size {vocab}"));
            }
            let needed = self.seq_pos + n;
            self.ensure_global_kv_capacity(needed)?;

            let active = self.shared.config.n_layer_kv;
            let act_s = active * self.shared.config.ple_dim;
            let full_s = self.shared.config.num_layers * self.shared.config.ple_dim;
            let ple_elems = if self.shared.config.ple_dim > 0 {
                n * act_s
            } else {
                0
            };
            self.ensure_segment_bufs(n, ple_elems)?;
            write_slice(&self.scratch.seg_token_ids, 0, token_ids);

            if self.shared.config.ple_dim > 0 {
                let rows =
                    ple_tok_rows.ok_or_else(|| "prefill requires ple_tok_rows".to_string())?;
                if rows.len() == n * full_s {
                    for i in 0..n {
                        write_slice(
                            &self.scratch.seg_ple_tok,
                            i * act_s,
                            &rows[i * full_s..i * full_s + act_s],
                        );
                    }
                } else if rows.len() == n * act_s {
                    write_slice(&self.scratch.seg_ple_tok, 0, rows);
                } else {
                    return Err(format!("ple_tok_rows len {} mismatch", rows.len()));
                }
            }

            let pos0 = self.seq_pos;
            self.run_enc("prefill segment", false, true, |enc| {
                let mut off = 0_usize;
                while off < n {
                    let cm = (n - off).min(GEMMA4_MAX_PREFILL_BATCH);
                    self.encode_forward_layers_at(
                        enc,
                        pos0 + off,
                        cm,
                        active,
                        false,
                        true,
                        &self.scratch.seg_token_ids,
                        off * 4,
                        &self.scratch.seg_ple_tok,
                        off * act_s * 4,
                    );
                    off += cm;
                }
            })?;
            self.seq_pos = needed;
            Ok(())
        }

        fn step_token_inner(
            &mut self,
            token_id: u32,
            ple_tok_row: Option<&[f32]>,
            want_logits: bool,
        ) -> Result<(u32, Option<Vec<f32>>), String> {
            let vocab = self.shared.config.vocab_size as u32;
            if token_id >= vocab {
                return Err(format!("token_id {token_id} >= vocab_size {vocab}"));
            }
            let needed = self.seq_pos + 1;
            self.ensure_global_kv_capacity(needed)?;
            write_slice(&self.scratch.token_ids, 0, &[token_id]);
            if self.shared.config.ple_dim > 0 {
                let exp = self.shared.config.num_layers * self.shared.config.ple_dim;
                let row =
                    ple_tok_row.ok_or_else(|| "step_token requires ple_tok_row".to_string())?;
                if row.len() != exp {
                    return Err(format!("ple_tok_row len {} != {exp}", row.len()));
                }
                write_slice(&self.scratch.ple_tok, 0, row);
            }
            let pos = self.seq_pos;
            // Serial encoder (`concurrent = false`) on M=1 decode eliminates ~350 global buffer
            // barriers and 2.5x CPU Obj-C encoding overhead (~0.35 ms/tok faster on M5 Max!).
            self.run_enc("step token", false, false, |enc| {
                let sh = &*self.shared;
                let s = &self.scratch;
                self.encode_forward_layers_at(
                    enc,
                    pos,
                    1,
                    sh.config.num_layers,
                    true,
                    false,
                    &s.token_ids,
                    0,
                    &s.ple_tok,
                    0,
                );
                let head = sh.output_head.as_ref().unwrap_or(&sh.token_embd);
                self.enc_gemv(enc, &s.x_norm, head, &s.logits, None, 1);
                if want_logits && sh.config.final_logit_softcapping > 0.0 {
                    let sp = [vocab, sh.config.final_logit_softcapping.to_bits(), 0, 0];
                    let gs = (sh.config.vocab_size.div_ceil(256), 1);
                    k1(enc, &sh.psos.softcap, &[&*s.logits], &sp, gs, 256);
                }
                if !want_logits {
                    let vp = [vocab, 0, 0, 0];
                    let b1: [Buf<'_>; 3] = [&*s.logits, &*s.argmax_s1_vals, &*s.argmax_s1_idxs];
                    k1(enc, &sh.psos.argmax_stage1, &b1, &vp, (256, 1), 256);
                    let b2: [Buf<'_>; 3] = [&*s.argmax_s1_vals, &*s.argmax_s1_idxs, &*s.argmax_out];
                    dispatch::<[u32; 4]>(
                        enc,
                        &sh.psos.argmax_stage2,
                        &b2,
                        None,
                        sz(1, 1),
                        sz(256, 1),
                    );
                }
            })?;
            self.seq_pos = needed;
            if want_logits {
                let logits =
                    read_shared_output_buffer(&self.scratch.logits, self.shared.config.vocab_size)
                        .map_err(|e| format!("read logits: {e}"))?;
                Ok((0, Some(logits)))
            } else {
                let id = read_shared_u32_scalar(&self.scratch.argmax_out)
                    .map_err(|e| format!("read argmax: {e}"))?;
                Ok((id, None))
            }
        }

        pub fn step_token_argmax(
            &mut self,
            token_id: u32,
            ple_tok_row: Option<&[f32]>,
        ) -> Result<u32, String> {
            Ok(self.step_token_inner(token_id, ple_tok_row, false)?.0)
        }

        pub fn step_token_logits(
            &mut self,
            token_id: u32,
            ple_tok_row: Option<&[f32]>,
        ) -> Result<Vec<f32>, String> {
            self.step_token_inner(token_id, ple_tok_row, true)?
                .1
                .ok_or_else(|| "step_token_logits returned no logits".to_string())
        }

        fn blit_kv_snapshot(
            &self,
            label: &str,
            bufs: &[Option<MtlBuf>; 4],
            copy_hb: [usize; 2],
            snap_stride: [usize; 2],
            to_snapshot: bool,
        ) -> Result<(), String> {
            let (swa_cap, glob_cap, n_kvh) = (
                self.swa_kv_cap,
                self.global_kv_cap,
                self.shared.config.num_kv_heads,
            );
            let kvs = &self.kv_caches;
            self.run_enc(label, true, false, |blit| {
                let mut off = [0_usize; 2];
                for kv in kvs {
                    let (idx, cap) = if kv.is_swa {
                        (0, swa_cap)
                    } else {
                        (1, glob_cap)
                    };
                    if let (Some(sk), Some(sv)) = (&bufs[idx * 2], &bufs[idx * 2 + 1]) {
                        let cap_stride = cap * kv.head_dim * 2;
                        for kvh in 0..n_kvh {
                            let live_off = kvh * cap_stride;
                            if to_snapshot {
                                blit_copy(blit, &kv.k, live_off, sk, off[idx], copy_hb[idx]);
                                blit_copy(blit, &kv.v, live_off, sv, off[idx], copy_hb[idx]);
                            } else {
                                blit_copy(blit, sk, off[idx], &kv.k, live_off, copy_hb[idx]);
                                blit_copy(blit, sv, off[idx], &kv.v, live_off, copy_hb[idx]);
                            }
                            off[idx] += snap_stride[idx];
                        }
                    }
                }
            })
        }

        fn kv_layout(&self) -> [usize; 5] {
            let n_swa = self.kv_caches.iter().filter(|k| k.is_swa).count();
            let c = &self.shared.config;
            [
                n_swa,
                self.kv_caches.len() - n_swa,
                c.num_kv_heads,
                c.head_dim_swa,
                c.head_dim_global,
            ]
        }

        pub fn snapshot_prefix(
            &self,
            prefix_len: usize,
            domain_id: u64,
        ) -> Result<Gemma4PrefixSnapshot, String> {
            if prefix_len == 0 || prefix_len > self.seq_pos {
                return Err(format!(
                    "invalid prefix_len {prefix_len} for seq_pos {}",
                    self.seq_pos
                ));
            }
            if self.swa_kv_cap > 0 && prefix_len < self.seq_pos && self.seq_pos > self.swa_kv_cap {
                return Err(
                    "cannot snapshot earlier prefix after SWA ring wrap; snapshot at boundary"
                        .to_string(),
                );
            }
            let layout = self.kv_layout();
            let swa_slots = if self.swa_kv_cap > 0 {
                prefix_len.min(self.swa_kv_cap)
            } else {
                0
            };
            let hb = [swa_slots * layout[3] * 2, prefix_len * layout[4] * 2];
            let bytes = [layout[0] * layout[2] * hb[0], layout[1] * layout[2] * hb[1]];
            // Unzeroed shared buffers: `blit_kv_snapshot` overwrites 100% of [0..bytes] on GPU,
            // avoiding tens of milliseconds of redundant CPU zero-fill page faults inside TTFT.
            let mk = |len: usize| {
                (len > 0)
                    .then(|| {
                        alloc_shared_buffer(&self.shared.device, len)
                            .map_err(|e| format!("alloc snapshot ({len} B): {e}"))
                    })
                    .transpose()
            };
            let bufs = [mk(bytes[0])?, mk(bytes[0])?, mk(bytes[1])?, mk(bytes[1])?];
            self.blit_kv_snapshot("prefix snapshot", &bufs, hb, hb, true)?;
            Ok(Gemma4PrefixSnapshot {
                prefix_len,
                domain_id,
                swa_slots,
                layout,
                bufs,
                bytes,
                zeroized: false,
            })
        }

        pub fn restore_prefix_len(
            &mut self,
            snap: &Gemma4PrefixSnapshot,
            target_len: usize,
            expected_domain_id: u64,
        ) -> Result<usize, String> {
            if snap.zeroized {
                return Err("cannot restore zeroized Gemma4PrefixSnapshot".to_string());
            }
            if snap.domain_id != expected_domain_id {
                return Err(format!(
                    "cross-domain restore denied: {} != {expected_domain_id}",
                    snap.domain_id
                ));
            }
            if snap.layout != self.kv_layout() {
                return Err("Gemma4PrefixSnapshot layout mismatch".to_string());
            }
            if !snap.can_partial_restore(target_len, self.swa_kv_cap) {
                return Err(format!(
                    "cannot restore prefix len {target_len} from snapshot len {} (swa_cap {})",
                    snap.prefix_len, self.swa_kv_cap
                ));
            }
            self.seq_pos = 0;
            self.ensure_global_kv_capacity(target_len)?;
            let swa_copy = if self.swa_kv_cap > 0 {
                target_len.min(self.swa_kv_cap)
            } else {
                0
            };
            let c = &self.shared.config;
            let copy_hb = [
                swa_copy * c.head_dim_swa * 2,
                target_len * c.head_dim_global * 2,
            ];
            let snap_stride = [
                snap.swa_slots * c.head_dim_swa * 2,
                snap.prefix_len * c.head_dim_global * 2,
            ];
            self.blit_kv_snapshot("prefix restore", &snap.bufs, copy_hb, snap_stride, false)?;
            self.seq_pos = target_len;
            Ok(target_len)
        }

        pub fn restore_prefix(
            &mut self,
            snap: &Gemma4PrefixSnapshot,
            expected_domain_id: u64,
        ) -> Result<usize, String> {
            self.restore_prefix_len(snap, snap.prefix_len, expected_domain_id)
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use super::{Gemma4ModelUpload, validate_gemma4_upload};
    const STUB_ERR: &str = "MetalResidentGemma4Session requires macOS/iOS with feature = \"metal\"";

    #[derive(Debug)]
    pub struct Gemma4PrefixSnapshot;
    impl Gemma4PrefixSnapshot {
        #[must_use]
        pub const fn prefix_len(&self) -> usize {
            0
        }
        #[must_use]
        pub const fn domain_id(&self) -> u64 {
            0
        }
        #[must_use]
        pub const fn approx_bytes(&self) -> usize {
            0
        }
        #[must_use]
        pub const fn can_partial_restore(&self, _: usize, _: usize) -> bool {
            false
        }
        pub fn zeroize_now(&mut self) {}
    }

    #[derive(Clone)]
    pub struct Gemma4SlotFactory;
    impl Gemma4SlotFactory {
        pub fn create_slot(&self) -> Result<MetalResidentGemma4Session, String> {
            Err(STUB_ERR.to_string())
        }
    }

    pub struct MetalResidentGemma4Session;
    impl MetalResidentGemma4Session {
        pub fn new(upload: Gemma4ModelUpload) -> Result<Self, String> {
            validate_gemma4_upload(&upload)?;
            Err(STUB_ERR.to_string())
        }
        #[must_use]
        pub fn slot_factory(&self) -> Gemma4SlotFactory {
            Gemma4SlotFactory
        }
        pub fn clone_shared_slot(&self) -> Result<Self, String> {
            Err(STUB_ERR.to_string())
        }
        pub fn reset_state(&mut self) {}
        #[must_use]
        pub const fn seq_pos(&self) -> usize {
            0
        }
        #[must_use]
        pub const fn max_seq_len(&self) -> usize {
            0
        }
        #[must_use]
        pub const fn current_global_kv_cap(&self) -> usize {
            0
        }
        #[must_use]
        pub const fn resident_bytes(&self) -> usize {
            0
        }
        #[must_use]
        pub const fn swa_kv_cap(&self) -> usize {
            0
        }
        pub fn prefill_tokens_batch(&mut self, _: &[u32], _: Option<&[f32]>) -> Result<(), String> {
            Err(STUB_ERR.to_string())
        }
        pub fn prefill_tokens_segment(
            &mut self,
            _: &[u32],
            _: Option<&[f32]>,
        ) -> Result<(), String> {
            Err(STUB_ERR.to_string())
        }
        pub fn step_token_argmax(&mut self, _: u32, _: Option<&[f32]>) -> Result<u32, String> {
            Err(STUB_ERR.to_string())
        }
        pub fn step_token_logits(&mut self, _: u32, _: Option<&[f32]>) -> Result<Vec<f32>, String> {
            Err(STUB_ERR.to_string())
        }
        pub fn step_batch_decode(
            _: &mut [&mut Self],
            _: &[super::Gemma4BatchDecodeInput<'_>],
        ) -> Result<Vec<super::Gemma4BatchDecodeOutput>, String> {
            Err(STUB_ERR.to_string())
        }
        pub fn prefill_batch_segments(
            _: &mut [&mut Self],
            _: &[super::Gemma4BatchPrefillItem<'_>],
        ) -> Result<(), String> {
            Err(STUB_ERR.to_string())
        }
        pub fn snapshot_prefix(&self, _: usize, _: u64) -> Result<Gemma4PrefixSnapshot, String> {
            Err(STUB_ERR.to_string())
        }
        pub fn restore_prefix_len(
            &mut self,
            _: &Gemma4PrefixSnapshot,
            _: usize,
            _: u64,
        ) -> Result<usize, String> {
            Err(STUB_ERR.to_string())
        }
        pub fn restore_prefix(
            &mut self,
            _: &Gemma4PrefixSnapshot,
            _: u64,
        ) -> Result<usize, String> {
            Err(STUB_ERR.to_string())
        }
    }
}

pub use imp::{Gemma4PrefixSnapshot, Gemma4SlotFactory, MetalResidentGemma4Session};

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
#[path = "metal_gemma4_batch_decode.rs"]
mod batch_decode;
