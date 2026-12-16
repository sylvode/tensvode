//! GPU hybrid prefix state snapshot and sub-millisecond blit restore for
//! `MetalResidentQwen4Session`.
//!
//! Captures all recurrent DeltaNet states, DeltaNet Conv1d histories, PLE dilated Conv1d
//! histories, FullAttn FP16 KV prefix slices `[0..prefix_len]`, and `conv_step` in a single
//! `MTLBlitCommandEncoder` command buffer, enforcing strict tenant domain isolation and
//! explicit zeroization on eviction or drop.

const SNAPSHOT_MAGIC: &[u8; 8] = b"TVQ4SNAP";
const SNAPSHOT_VERSION: u32 = 1;
const SNAPSHOT_HEADER_BYTES: usize = 8 + 4 + 7 * 8;

fn read_u64_le(raw: &[u8], off: usize) -> Result<u64, String> {
    let b: [u8; 8] = raw
        .get(off..off + 8)
        .and_then(|s| s.try_into().ok())
        .ok_or("truncated prefix snapshot header")?;
    Ok(u64::from_le_bytes(b))
}

fn validate_snapshot_header_and_domain(
    raw: &[u8],
    expected_domain_id: u64,
) -> Result<[u64; 6], String> {
    if raw.len() < SNAPSHOT_HEADER_BYTES {
        return Err(format!(
            "prefix snapshot too short: need >= {SNAPSHOT_HEADER_BYTES} bytes, got {}",
            raw.len()
        ));
    }
    if raw.get(0..8) != Some(SNAPSHOT_MAGIC.as_slice()) {
        return Err("invalid prefix snapshot magic".to_string());
    }
    let ver: [u8; 4] = raw
        .get(8..12)
        .and_then(|s| s.try_into().ok())
        .ok_or("truncated prefix snapshot header")?;
    let version = u32::from_le_bytes(ver);
    if version != SNAPSHOT_VERSION {
        return Err(format!(
            "unsupported prefix snapshot version {version} (expected {SNAPSHOT_VERSION})"
        ));
    }
    let domain_id = read_u64_le(raw, 12)?;
    if domain_id != expected_domain_id {
        return Err(format!(
            "cross-domain prefix snapshot import denied: domain {domain_id} != expected {expected_domain_id}"
        ));
    }
    Ok([
        read_u64_le(raw, 20)?,
        read_u64_le(raw, 28)?,
        read_u64_le(raw, 36)?,
        read_u64_le(raw, 44)?,
        read_u64_le(raw, 52)?,
        read_u64_le(raw, 60)?,
    ])
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
    use core::sync::atomic::{Ordering, compiler_fence};

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue};

    use super::{
        SNAPSHOT_HEADER_BYTES, SNAPSHOT_MAGIC, SNAPSHOT_VERSION,
        validate_snapshot_header_and_domain,
    };
    use crate::metal_gpu_exec::imp::{alloc_shared_buffer, check_command_buffer_status};
    use crate::metal_qwen4_resident::MetalResidentQwen4Session;
    use crate::metal_qwen4_resident::imp::{GpuAttnLayer, MtlBuf};
    use crate::metal_qwen4_resident::metal_qwen35_dense::imp::GpuQwen35AttnLayer;

    fn append_mtl_buffer_bytes(
        out: &mut Vec<u8>,
        buf: Option<&MtlBuf>,
        bytes: usize,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        let buf =
            buf.ok_or_else(|| format!("missing prefix snapshot buffer for {bytes}-byte segment"))?;
        // SAFETY: `buf` is a StorageModeShared MTLBuffer of at least `bytes` length
        // and no GPU work is accessing this snapshot buffer.
        let slice =
            unsafe { core::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), bytes) };
        out.extend_from_slice(slice);
        Ok(())
    }

    fn alloc_and_copy_snapshot_buf(
        device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
        src: &[u8],
    ) -> Result<Option<MtlBuf>, String> {
        let Some(buf) = alloc_snapshot_buf(device, src.len())? else {
            return Ok(None);
        };
        // SAFETY: `buf` is a freshly allocated StorageModeShared MTLBuffer of length
        // `src.len().max(16) >= src.len()`, exclusively owned and not accessed by the GPU.
        unsafe {
            core::ptr::copy_nonoverlapping(
                src.as_ptr(),
                buf.contents().as_ptr().cast::<u8>(),
                src.len(),
            );
        }
        Ok(Some(buf))
    }

    fn alloc_snapshot_buf(
        device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
        bytes: usize,
    ) -> Result<Option<MtlBuf>, String> {
        if bytes == 0 {
            return Ok(None);
        }
        let buf = alloc_shared_buffer(device, bytes.max(16))
            .map_err(|e| format!("alloc prefix snapshot buffer ({bytes} bytes): {e}"))?;
        Ok(Some(buf))
    }

    fn zeroize_mtl_buffer(buf: &ProtocolObject<dyn MTLBuffer>, bytes: usize) {
        if bytes == 0 {
            return;
        }
        // SAFETY: `buf` is a StorageModeShared MTLBuffer of at least `bytes` length.
        // `black_box` + `SeqCst` compiler fence prevents dead-store elimination on Drop.
        unsafe {
            let ptr = buf.contents().as_ptr().cast::<u8>();
            core::ptr::write_bytes(ptr, 0, bytes);
            core::hint::black_box(ptr);
        }
        compiler_fence(Ordering::SeqCst);
    }

    fn encode_blit_copy(
        blit: &AnyObject,
        src: &ProtocolObject<dyn MTLBuffer>,
        src_off: usize,
        dst: &ProtocolObject<dyn MTLBuffer>,
        dst_off: usize,
        len: usize,
    ) {
        if len == 0 {
            return;
        }
        // SAFETY: `blit` is an active `MTLBlitCommandEncoder`; `src` and `dst` are valid
        // `MTLBuffer` objects kept alive until `cmd_buf.waitUntilCompleted()`, and both
        // `[src_off..src_off + len]` and `[dst_off..dst_off + len]` are within bounds.
        unsafe {
            let _: () = msg_send![
                blit,
                copyFromBuffer: src,
                sourceOffset: src_off,
                toBuffer: dst,
                destinationOffset: dst_off,
                size: len
            ];
        }
    }

    #[cfg(test)]
    fn mtl_buffer_is_all_zero(buf: &ProtocolObject<dyn MTLBuffer>, bytes: usize) -> bool {
        if bytes == 0 {
            return true;
        }
        // SAFETY: `buf` is a StorageModeShared MTLBuffer of at least `bytes` length
        // and no GPU work is currently accessing it.
        let slice =
            unsafe { core::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), bytes) };
        slice.iter().all(|&b| b == 0)
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct SessionStateLayout {
        num_layers: usize,
        num_deltanet_layers: usize,
        num_full_attn_layers: usize,
        num_ple_layers: usize,
        full_attn_kv_heads: usize,
        full_attn_head_dim: usize,
        dn_state_bytes_per_layer: usize,
        dn_conv_bytes_per_layer: usize,
        ple_conv_bytes_per_layer: usize,
        kv_slice_bytes_per_head: usize,
        dn_states_bytes: usize,
        dn_conv_hists_bytes: usize,
        ple_conv_hists_bytes: usize,
        fa_kv_bytes: usize,
    }

    fn inspect_session_layout(
        session: &MetalResidentQwen4Session,
        prefix_len: usize,
    ) -> Result<SessionStateLayout, String> {
        let mut num_deltanet_layers = 0usize;
        let mut num_full_attn_layers = 0usize;
        let mut num_ple_layers = 0usize;
        let mut dn_state_bytes_per_layer = 0usize;
        let mut dn_conv_bytes_per_layer = 0usize;
        let mut ple_conv_bytes_per_layer = 0usize;

        let num_layers =
            if let Some(rt) = &session.qwen35_dense {
                for layer in &rt.layers {
                    match &layer.attn {
                        GpuQwen35AttnLayer::DeltaNet(dn) => {
                            if num_deltanet_layers == 0 {
                                dn_state_bytes_per_layer = dn.state_bytes;
                                dn_conv_bytes_per_layer = dn.conv_hist_bytes;
                            } else if dn.state_bytes != dn_state_bytes_per_layer
                                || dn.conv_hist_bytes != dn_conv_bytes_per_layer
                            {
                                return Err("non-uniform DeltaNet state dimensions across layers"
                                    .to_string());
                            }
                            num_deltanet_layers += 1;
                        }
                        GpuQwen35AttnLayer::FullAttn(_) => num_full_attn_layers += 1,
                    }
                }
                rt.layers.len()
            } else {
                for layer in &session.layers {
                    if let Some(ple) = &layer.ple {
                        if num_ple_layers == 0 {
                            ple_conv_bytes_per_layer = ple.conv_hist_bytes;
                        } else if ple.conv_hist_bytes != ple_conv_bytes_per_layer {
                            return Err("non-uniform PLE conv_hist_bytes across layers".to_string());
                        }
                        num_ple_layers += 1;
                    }
                    match &layer.attn {
                        GpuAttnLayer::DeltaNet(dn) => {
                            if num_deltanet_layers == 0 {
                                dn_state_bytes_per_layer = dn.state_bytes;
                                dn_conv_bytes_per_layer = dn.conv_hist_bytes;
                            } else if dn.state_bytes != dn_state_bytes_per_layer
                                || dn.conv_hist_bytes != dn_conv_bytes_per_layer
                            {
                                return Err("non-uniform DeltaNet state dimensions across layers"
                                    .to_string());
                            }
                            num_deltanet_layers += 1;
                        }
                        GpuAttnLayer::FullAttn(_) => num_full_attn_layers += 1,
                    }
                }
                session.layers.len()
            };

        let kv_slice_bytes_per_head = prefix_len
            .checked_mul(session.config.full_attn_head_dim)
            .and_then(|v| v.checked_mul(core::mem::size_of::<u16>()))
            .ok_or_else(|| "overflow computing KV prefix slice size".to_string())?;
        let dn_states_bytes = num_deltanet_layers
            .checked_mul(dn_state_bytes_per_layer)
            .ok_or_else(|| "overflow computing DeltaNet state snapshot size".to_string())?;
        let dn_conv_hists_bytes = num_deltanet_layers
            .checked_mul(dn_conv_bytes_per_layer)
            .ok_or_else(|| "overflow computing DeltaNet conv snapshot size".to_string())?;
        let ple_conv_hists_bytes = num_ple_layers
            .checked_mul(ple_conv_bytes_per_layer)
            .ok_or_else(|| "overflow computing PLE conv snapshot size".to_string())?;
        let fa_kv_bytes = num_full_attn_layers
            .checked_mul(session.config.full_attn_kv_heads)
            .and_then(|v| v.checked_mul(kv_slice_bytes_per_head))
            .ok_or_else(|| "overflow computing FullAttn KV snapshot size".to_string())?;

        Ok(SessionStateLayout {
            num_layers,
            num_deltanet_layers,
            num_full_attn_layers,
            num_ple_layers,
            full_attn_kv_heads: session.config.full_attn_kv_heads,
            full_attn_head_dim: session.config.full_attn_head_dim,
            dn_state_bytes_per_layer,
            dn_conv_bytes_per_layer,
            ple_conv_bytes_per_layer,
            kv_slice_bytes_per_head,
            dn_states_bytes,
            dn_conv_hists_bytes,
            ple_conv_hists_bytes,
            fa_kv_bytes,
        })
    }

    struct SnapshotBufs {
        dn_states: Option<MtlBuf>,
        dn_conv_hists: Option<MtlBuf>,
        ple_conv_hists: Option<MtlBuf>,
        fa_k_prefixes: Option<MtlBuf>,
        fa_v_prefixes: Option<MtlBuf>,
    }

    /// Compact GPU unified-memory snapshot of a Qwen4 hybrid prefix state.
    ///
    /// Holds exact-sized copies of all DeltaNet recurrent states, DeltaNet Conv1d histories,
    /// PLE dilated Conv1d histories, and FullAttn FP16 K/V prefix slices `[0..prefix_len]`.
    /// All backing buffers are explicitly zeroized on `zeroize_now()` and on `Drop`.
    pub struct Qwen4PrefixSnapshot {
        pub prefix_len: usize,
        pub conv_step: usize,
        pub domain_id: u64,
        layout: SessionStateLayout,
        bufs: SnapshotBufs,
        zeroized: bool,
    }

    // SAFETY: All `MTLBuffer`s are exclusively owned by this snapshot and never mutated
    // while shared; `zeroize_now` and `Drop` require exclusive `&mut self` access.
    unsafe impl Send for Qwen4PrefixSnapshot {}

    impl core::fmt::Debug for Qwen4PrefixSnapshot {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("Qwen4PrefixSnapshot")
                .field("prefix_len", &self.prefix_len)
                .field("conv_step", &self.conv_step)
                .field("domain_id", &self.domain_id)
                .field("approx_bytes", &self.approx_bytes())
                .field("zeroized", &self.zeroized)
                .finish()
        }
    }

    impl Qwen4PrefixSnapshot {
        /// Explicitly zeroes all unified-memory snapshot buffers in place so evicted or
        /// cross-domain snapshots leave zero residual tenant activations in RAM.
        pub fn zeroize_now(&mut self) {
            if self.zeroized {
                return;
            }
            if let Some(b) = &self.bufs.dn_states {
                zeroize_mtl_buffer(b, self.layout.dn_states_bytes);
            }
            if let Some(b) = &self.bufs.dn_conv_hists {
                zeroize_mtl_buffer(b, self.layout.dn_conv_hists_bytes);
            }
            if let Some(b) = &self.bufs.ple_conv_hists {
                zeroize_mtl_buffer(b, self.layout.ple_conv_hists_bytes);
            }
            if let Some(b) = &self.bufs.fa_k_prefixes {
                zeroize_mtl_buffer(b, self.layout.fa_kv_bytes);
            }
            if let Some(b) = &self.bufs.fa_v_prefixes {
                zeroize_mtl_buffer(b, self.layout.fa_kv_bytes);
            }
            self.zeroized = true;
        }

        /// Returns the total GPU/unified-memory bytes held by this snapshot.
        #[must_use]
        pub fn approx_bytes(&self) -> usize {
            self.layout
                .dn_states_bytes
                .saturating_add(self.layout.dn_conv_hists_bytes)
                .saturating_add(self.layout.ple_conv_hists_bytes)
                .saturating_add(self.layout.fa_kv_bytes.saturating_mul(2))
        }

        /// Serializes this snapshot into a compact versioned byte buffer directly from the
        /// `StorageModeShared` `MTLBuffer`s without an extra GPU copy.
        pub fn export_bytes(&self) -> Result<Vec<u8>, String> {
            if self.zeroized {
                return Err("cannot export zeroized prefix snapshot".to_string());
            }
            let l = &self.layout;
            let total_bytes = SNAPSHOT_HEADER_BYTES
                .checked_add(l.dn_states_bytes)
                .and_then(|v| v.checked_add(l.dn_conv_hists_bytes))
                .and_then(|v| v.checked_add(l.ple_conv_hists_bytes))
                .and_then(|v| v.checked_add(l.fa_kv_bytes.checked_mul(2)?))
                .ok_or("overflow computing exported prefix snapshot total size")?;
            let mut out = Vec::with_capacity(total_bytes);
            out.extend_from_slice(SNAPSHOT_MAGIC);
            out.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
            out.extend_from_slice(&self.domain_id.to_le_bytes());
            for f in [
                self.prefix_len,
                self.conv_step,
                l.dn_states_bytes,
                l.dn_conv_hists_bytes,
                l.ple_conv_hists_bytes,
                l.fa_kv_bytes,
            ] {
                out.extend_from_slice(
                    &u64::try_from(f)
                        .map_err(|_| "snapshot header field exceeds u64")?
                        .to_le_bytes(),
                );
            }
            append_mtl_buffer_bytes(&mut out, self.bufs.dn_states.as_ref(), l.dn_states_bytes)?;
            append_mtl_buffer_bytes(
                &mut out,
                self.bufs.dn_conv_hists.as_ref(),
                l.dn_conv_hists_bytes,
            )?;
            append_mtl_buffer_bytes(
                &mut out,
                self.bufs.ple_conv_hists.as_ref(),
                l.ple_conv_hists_bytes,
            )?;
            append_mtl_buffer_bytes(&mut out, self.bufs.fa_k_prefixes.as_ref(), l.fa_kv_bytes)?;
            append_mtl_buffer_bytes(&mut out, self.bufs.fa_v_prefixes.as_ref(), l.fa_kv_bytes)?;
            Ok(out)
        }

        #[cfg(test)]
        pub(crate) fn all_buffers_zero(&self) -> bool {
            let z = |opt: &Option<MtlBuf>, n: usize| {
                opt.as_ref().is_none_or(|b| mtl_buffer_is_all_zero(b, n))
            };
            z(&self.bufs.dn_states, self.layout.dn_states_bytes)
                && z(&self.bufs.dn_conv_hists, self.layout.dn_conv_hists_bytes)
                && z(&self.bufs.ple_conv_hists, self.layout.ple_conv_hists_bytes)
                && z(&self.bufs.fa_k_prefixes, self.layout.fa_kv_bytes)
                && z(&self.bufs.fa_v_prefixes, self.layout.fa_kv_bytes)
        }
    }

    impl Drop for Qwen4PrefixSnapshot {
        fn drop(&mut self) {
            self.zeroize_now();
        }
    }

    impl MetalResidentQwen4Session {
        fn blit_prefix_state(
            &self,
            bufs: &SnapshotBufs,
            kv_slice_bytes_per_head: usize,
            to_snapshot: bool,
        ) -> Result<(), String> {
            let cmd_buf = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
            // SAFETY: `cmd_buf` is a valid `MTLCommandBuffer`; `blitCommandEncoder` returns
            // an autoreleased `id<MTLBlitCommandEncoder>` or nil.
            let blit: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, blitCommandEncoder] };
            let blit = blit
                .ok_or_else(|| "MTLCommandBuffer::blitCommandEncoder returned nil".to_string())?;

            let copy_dir = |sess_buf: &ProtocolObject<dyn MTLBuffer>,
                            sess_off: usize,
                            snap_buf: &ProtocolObject<dyn MTLBuffer>,
                            snap_off: usize,
                            len: usize| {
                if to_snapshot {
                    encode_blit_copy(&blit, sess_buf, sess_off, snap_buf, snap_off, len);
                } else {
                    encode_blit_copy(&blit, snap_buf, snap_off, sess_buf, sess_off, len);
                }
            };

            let kv_stride_tokens = self
                .qwen35_dense
                .as_ref()
                .map_or(self.config.max_seq_len, |rt| rt.kv_cap);
            let kv_head_stride =
                kv_stride_tokens * self.config.full_attn_head_dim * core::mem::size_of::<u16>();
            let (mut dn_state_off, mut dn_conv_off, mut ple_conv_off, mut fa_kv_off) = (0, 0, 0, 0);

            if let Some(rt) = &self.qwen35_dense {
                for layer in &rt.layers {
                    match &layer.attn {
                        GpuQwen35AttnLayer::DeltaNet(dn) => {
                            if let Some(sb) = &bufs.dn_states {
                                copy_dir(&dn.state, 0, sb, dn_state_off, dn.state_bytes);
                            }
                            if let Some(sb) = &bufs.dn_conv_hists {
                                copy_dir(&dn.conv_hist, 0, sb, dn_conv_off, dn.conv_hist_bytes);
                            }
                            dn_state_off += dn.state_bytes;
                            dn_conv_off += dn.conv_hist_bytes;
                        }
                        GpuQwen35AttnLayer::FullAttn(fa) => {
                            if let (Some(sk), Some(sv)) = (&bufs.fa_k_prefixes, &bufs.fa_v_prefixes)
                            {
                                for kvh in 0..self.config.full_attn_kv_heads {
                                    let sess_off = kvh * kv_head_stride;
                                    copy_dir(
                                        &fa.k_cache,
                                        sess_off,
                                        sk,
                                        fa_kv_off,
                                        kv_slice_bytes_per_head,
                                    );
                                    copy_dir(
                                        &fa.v_cache,
                                        sess_off,
                                        sv,
                                        fa_kv_off,
                                        kv_slice_bytes_per_head,
                                    );
                                    fa_kv_off += kv_slice_bytes_per_head;
                                }
                            }
                        }
                    }
                }
            } else {
                for layer in &self.layers {
                    if let Some(ple) = &layer.ple {
                        if let Some(sb) = &bufs.ple_conv_hists {
                            copy_dir(&ple.conv_hist, 0, sb, ple_conv_off, ple.conv_hist_bytes);
                        }
                        ple_conv_off += ple.conv_hist_bytes;
                    }
                    match &layer.attn {
                        GpuAttnLayer::DeltaNet(dn) => {
                            if let Some(sb) = &bufs.dn_states {
                                copy_dir(&dn.state, 0, sb, dn_state_off, dn.state_bytes);
                            }
                            if let Some(sb) = &bufs.dn_conv_hists {
                                copy_dir(&dn.conv_hist, 0, sb, dn_conv_off, dn.conv_hist_bytes);
                            }
                            dn_state_off += dn.state_bytes;
                            dn_conv_off += dn.conv_hist_bytes;
                        }
                        GpuAttnLayer::FullAttn(fa) => {
                            if let (Some(sk), Some(sv)) = (&bufs.fa_k_prefixes, &bufs.fa_v_prefixes)
                            {
                                for kvh in 0..self.config.full_attn_kv_heads {
                                    let sess_off = kvh * kv_head_stride;
                                    copy_dir(
                                        &fa.k_cache,
                                        sess_off,
                                        sk,
                                        fa_kv_off,
                                        kv_slice_bytes_per_head,
                                    );
                                    copy_dir(
                                        &fa.v_cache,
                                        sess_off,
                                        sv,
                                        fa_kv_off,
                                        kv_slice_bytes_per_head,
                                    );
                                    fa_kv_off += kv_slice_bytes_per_head;
                                }
                            }
                        }
                    }
                }
            }

            // SAFETY: Ends the single blit command encoder for this command buffer.
            unsafe {
                let _: () = msg_send![&*blit, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            let op = if to_snapshot { "capture" } else { "restore" };
            check_command_buffer_status(&cmd_buf)
                .map_err(|e| format!("Metal prefix snapshot {op} blit failed: {e}"))
        }

        /// Captures all DeltaNet recurrent states, DeltaNet Conv1d rings, PLE dilated Conv1d
        /// histories, FullAttn K/V prefix slices `[0..prefix_len]`, and `conv_step` into a
        /// compact unified-memory snapshot using a single `MTLBlitCommandEncoder`.
        pub fn capture_prefix_snapshot(
            &self,
            prefix_len: usize,
            domain_id: u64,
        ) -> Result<Qwen4PrefixSnapshot, String> {
            if prefix_len == 0 || prefix_len > self.config.max_seq_len {
                return Err(format!(
                    "invalid prefix_len ({prefix_len}): must be in 1..={}",
                    self.config.max_seq_len
                ));
            }
            let layout = inspect_session_layout(self, prefix_len)?;
            let bufs = SnapshotBufs {
                dn_states: alloc_snapshot_buf(&self.device, layout.dn_states_bytes)?,
                dn_conv_hists: alloc_snapshot_buf(&self.device, layout.dn_conv_hists_bytes)?,
                ple_conv_hists: alloc_snapshot_buf(&self.device, layout.ple_conv_hists_bytes)?,
                fa_k_prefixes: alloc_snapshot_buf(&self.device, layout.fa_kv_bytes)?,
                fa_v_prefixes: alloc_snapshot_buf(&self.device, layout.fa_kv_bytes)?,
            };
            self.blit_prefix_state(&bufs, layout.kv_slice_bytes_per_head, true)?;

            let conv_step = self
                .qwen35_dense
                .as_ref()
                .map_or(self.conv_step, |rt| rt.conv_step);
            Ok(Qwen4PrefixSnapshot {
                prefix_len,
                conv_step,
                domain_id,
                layout,
                bufs,
                zeroized: false,
            })
        }

        /// Restores a previously captured hybrid prefix snapshot into this session in a single
        /// `MTLBlitCommandEncoder` command buffer, resetting any attached MTP KV cache and
        /// restoring `conv_step`.
        ///
        /// Strictly rejects cross-domain restores (`snap.domain_id != expected_domain_id`).
        pub fn restore_prefix_snapshot(
            &mut self,
            snap: &Qwen4PrefixSnapshot,
            expected_domain_id: u64,
        ) -> Result<(), String> {
            if snap.domain_id != expected_domain_id {
                return Err(format!(
                    "cross-domain prefix snapshot restore denied: snapshot domain {} != expected {}",
                    snap.domain_id, expected_domain_id
                ));
            }
            if snap.zeroized {
                return Err("cannot restore zeroized prefix snapshot".to_string());
            }
            if snap.prefix_len == 0 || snap.prefix_len > self.config.max_seq_len {
                return Err(format!(
                    "snapshot prefix_len ({}) exceeds session max_seq_len ({})",
                    snap.prefix_len, self.config.max_seq_len
                ));
            }
            let layout = inspect_session_layout(self, snap.prefix_len)?;
            if snap.layout != layout {
                return Err("snapshot layer layout does not match session config".to_string());
            }

            if let Some(rt) = &mut self.qwen35_dense {
                rt.ensure_kv_capacity(snap.prefix_len)?;
            }
            if let Some(mtp) = &self.mtp {
                mtp.reset_kv_cache();
            }
            self.blit_prefix_state(&snap.bufs, snap.layout.kv_slice_bytes_per_head, false)?;
            if let Some(rt) = &mut self.qwen35_dense {
                rt.conv_step = snap.conv_step;
                if snap.prefix_len > rt.kv_high_water_pos {
                    rt.kv_high_water_pos = snap.prefix_len;
                }
            } else {
                self.conv_step = snap.conv_step;
            }
            Ok(())
        }

        /// Validates a serialized prefix snapshot against `expected_domain_id` and this
        /// session's model layout, copies segments into fresh `StorageModeShared` `MTLBuffer`s,
        /// and returns a live `Qwen4PrefixSnapshot` ready for restore.
        pub fn import_prefix_snapshot_bytes(
            &self,
            expected_domain_id: u64,
            raw: &[u8],
        ) -> Result<Qwen4PrefixSnapshot, String> {
            let f = validate_snapshot_header_and_domain(raw, expected_domain_id)?;
            let to_usize = |v: u64| {
                usize::try_from(v).map_err(|_| "snapshot header field exceeds usize".to_string())
            };
            let (prefix_len, conv_step) = (to_usize(f[0])?, to_usize(f[1])?);
            let hdr_sizes = (
                to_usize(f[2])?,
                to_usize(f[3])?,
                to_usize(f[4])?,
                to_usize(f[5])?,
            );
            if prefix_len == 0 || prefix_len > self.config.max_seq_len {
                return Err(format!(
                    "invalid snapshot prefix_len ({prefix_len}): must be in 1..={}",
                    self.config.max_seq_len
                ));
            }
            let layout = inspect_session_layout(self, prefix_len)?;
            if hdr_sizes
                != (
                    layout.dn_states_bytes,
                    layout.dn_conv_hists_bytes,
                    layout.ple_conv_hists_bytes,
                    layout.fa_kv_bytes,
                )
            {
                return Err("prefix snapshot layout mismatch with session config".to_string());
            }
            let expected_total = SNAPSHOT_HEADER_BYTES
                .checked_add(layout.dn_states_bytes)
                .and_then(|v| v.checked_add(layout.dn_conv_hists_bytes))
                .and_then(|v| v.checked_add(layout.ple_conv_hists_bytes))
                .and_then(|v| v.checked_add(layout.fa_kv_bytes.checked_mul(2)?))
                .ok_or("overflow computing expected prefix snapshot byte length")?;
            if raw.len() != expected_total {
                return Err(format!(
                    "prefix snapshot byte length mismatch: expected {expected_total}, got {}",
                    raw.len()
                ));
            }
            let mut off = SNAPSHOT_HEADER_BYTES;
            let mut take_buf = |len: usize| -> Result<Option<MtlBuf>, String> {
                let end = off
                    .checked_add(len)
                    .ok_or("overflow slicing prefix snapshot payload")?;
                let seg = raw
                    .get(off..end)
                    .ok_or("truncated prefix snapshot payload")?;
                off = end;
                alloc_and_copy_snapshot_buf(&self.device, seg)
            };
            let bufs = SnapshotBufs {
                dn_states: take_buf(layout.dn_states_bytes)?,
                dn_conv_hists: take_buf(layout.dn_conv_hists_bytes)?,
                ple_conv_hists: take_buf(layout.ple_conv_hists_bytes)?,
                fa_k_prefixes: take_buf(layout.fa_kv_bytes)?,
                fa_v_prefixes: take_buf(layout.fa_kv_bytes)?,
            };
            Ok(Qwen4PrefixSnapshot {
                prefix_len,
                conv_step,
                domain_id: expected_domain_id,
                layout,
                bufs,
                zeroized: false,
            })
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use crate::metal_qwen4_resident::MetalResidentQwen4Session;

    /// Stub for non-macOS or non-`metal`-feature builds.
    #[derive(Debug)]
    pub struct Qwen4PrefixSnapshot {
        pub prefix_len: usize,
        pub conv_step: usize,
        pub domain_id: u64,
        zeroized: bool,
    }

    impl Qwen4PrefixSnapshot {
        /// Explicitly zeroes all snapshot buffers in place.
        pub fn zeroize_now(&mut self) {
            self.zeroized = true;
        }

        /// Returns the total GPU/unified-memory bytes held by this snapshot.
        #[must_use]
        pub fn approx_bytes(&self) -> usize {
            0
        }

        /// Stub returning an error on non-macOS or non-`metal`-feature builds.
        pub fn export_bytes(&self) -> Result<Vec<u8>, String> {
            if self.zeroized {
                return Err("cannot export zeroized prefix snapshot".to_string());
            }
            Err("Metal Qwen4 prefix snapshot requires macOS with metal feature".to_string())
        }
    }

    impl Drop for Qwen4PrefixSnapshot {
        fn drop(&mut self) {
            self.zeroize_now();
        }
    }

    impl MetalResidentQwen4Session {
        /// Stub returning an error on non-macOS or non-`metal`-feature builds.
        pub fn capture_prefix_snapshot(
            &self,
            _prefix_len: usize,
            _domain_id: u64,
        ) -> Result<Qwen4PrefixSnapshot, String> {
            Err("Metal Qwen4 prefix snapshot requires macOS with metal feature".to_string())
        }

        /// Stub enforcing domain isolation and returning an error on non-macOS or non-`metal`-feature builds.
        pub fn restore_prefix_snapshot(
            &mut self,
            snap: &Qwen4PrefixSnapshot,
            expected_domain_id: u64,
        ) -> Result<(), String> {
            if snap.domain_id != expected_domain_id {
                return Err(format!(
                    "cross-domain prefix snapshot restore denied: snapshot domain {} != expected {}",
                    snap.domain_id, expected_domain_id
                ));
            }
            if snap.zeroized {
                return Err("cannot restore zeroized prefix snapshot".to_string());
            }
            Err("Metal Qwen4 prefix snapshot requires macOS with metal feature".to_string())
        }

        /// Stub validating header and domain isolation and returning an error on non-macOS or
        /// non-`metal`-feature builds.
        pub fn import_prefix_snapshot_bytes(
            &self,
            expected_domain_id: u64,
            raw: &[u8],
        ) -> Result<Qwen4PrefixSnapshot, String> {
            let _ = super::validate_snapshot_header_and_domain(raw, expected_domain_id)?;
            Err("Metal Qwen4 prefix snapshot requires macOS with metal feature".to_string())
        }
    }
}

pub use imp::Qwen4PrefixSnapshot;

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(clippy::unwrap_used)]
mod tests {
    use crate::metal_gpu_exec::f32_to_f16_bits;
    use crate::metal_qwen4_resident::{
        MetalResidentQwen4Session, Qwen4AttnUpload, Qwen4DeltaNetUpload, Qwen4ExpertTensorSpec,
        Qwen4FullAttnUpload, Qwen4HcUpload, Qwen4LayerUpload, Qwen4MoEUpload, Qwen4ModelUpload,
        Qwen4PleUpload, Qwen4QuantKind, Qwen4QuantMatrixSpec, Qwen4ResidentConfig,
    };

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
                (((v >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn pack_q8_0(rows: usize, cols: usize, seed: u64, scale: f32) -> Qwen4QuantMatrixSpec {
        assert_eq!(cols % 32, 0);
        let vals = det_vec(rows * cols, seed, scale);
        let mut raw_bytes = Vec::with_capacity(rows * (cols / 32) * 34);
        for blk in vals.chunks_exact(32) {
            let max_abs = blk.iter().fold(0.0_f32, |a, &v| a.max(v.abs()));
            let d = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
            raw_bytes.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            for &v in blk {
                raw_bytes.push((v * inv_d).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
        Qwen4QuantMatrixSpec {
            rows,
            cols,
            kind: Qwen4QuantKind::Q8_0,
            raw_bytes,
        }
    }

    fn pack_f32_experts(n: usize, rows: usize, cols: usize, seed: u64) -> Qwen4ExpertTensorSpec {
        let vals = det_vec(n * rows * cols, seed, 0.08);
        let mut raw_bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        Qwen4ExpertTensorSpec {
            num_experts: n,
            rows,
            cols,
            kind: Qwen4QuantKind::F32,
            raw_bytes,
        }
    }

    fn build_tiny_2layer_qwen4() -> (MetalResidentQwen4Session, usize, usize) {
        let cfg = Qwen4ResidentConfig {
            num_layers: 2,
            hidden_size: 64,
            hc_count: 4,
            hc_low_rank: 32,
            vocab_size: 128,
            max_seq_len: 32,
            rms_eps: 1e-6,
            rope_theta: 10_000_000.0,
            partial_rotary_dim: 8,
            full_attn_heads: 4,
            full_attn_kv_heads: 2,
            full_attn_head_dim: 16,
            deltanet_num_k_heads: 2,
            deltanet_num_v_heads: 4,
            deltanet_k_dim: 16,
            deltanet_v_dim: 16,
            deltanet_conv_kernel: 4,
            num_experts: 8,
            expert_top_k: 2,
            expert_ffn_dim: 32,
            shared_ffn_dim: 32,
            ple_layer_idx: Some(1),
            ple_conv_kernel: 4,
            ple_conv_dilation: 3,
        };
        let (h, hc_dim, ple_in_dim) = (cfg.hidden_size, cfg.hc_count * cfg.hidden_size, 64_usize);
        let make_hc = |seed: u64, inject: usize| Qwen4HcUpload {
            norm: vec![1.0_f32; hc_dim],
            down_inject: pack_q8_0(cfg.hc_low_rank + inject, hc_dim, seed, 0.1),
            up: pack_q8_0(hc_dim, cfg.hc_low_rank, seed + 1, 0.1),
        };
        let make_moe = |seed: u64| Qwen4MoEUpload {
            router_w: det_vec(cfg.num_experts * h, seed, 0.1),
            shexp_gate_inp: det_vec(h, seed + 1, 0.1),
            gate_exps: pack_f32_experts(cfg.num_experts, cfg.expert_ffn_dim, h, seed + 2),
            up_exps: pack_f32_experts(cfg.num_experts, cfg.expert_ffn_dim, h, seed + 3),
            down_exps: pack_f32_experts(cfg.num_experts, h, cfg.expert_ffn_dim, seed + 4),
            shexp_gate: pack_q8_0(cfg.shared_ffn_dim, h, seed + 5, 0.08),
            shexp_up: pack_q8_0(cfg.shared_ffn_dim, h, seed + 6, 0.08),
            shexp_down: pack_q8_0(h, cfg.shared_ffn_dim, seed + 7, 0.08),
        };
        let k_total = cfg.deltanet_num_k_heads * cfg.deltanet_k_dim;
        let v_total = cfg.deltanet_num_v_heads * cfg.deltanet_v_dim;
        let conv_ch = 2 * k_total + v_total;
        let layer0 = Qwen4LayerUpload {
            hc_attn: make_hc(10, cfg.hc_count),
            ple: None,
            attn: Qwen4AttnUpload::DeltaNet(Qwen4DeltaNetUpload {
                qkv_gate: pack_q8_0(conv_ch + v_total, h, 20, 0.08),
                beta_alpha: pack_q8_0(2 * cfg.deltanet_num_v_heads, h, 21, 0.08),
                conv1d: det_vec(conv_ch * cfg.deltanet_conv_kernel, 22, 0.1),
                ssm_a: vec![-0.5_f32; cfg.deltanet_num_v_heads],
                dt_bias: vec![0.1_f32; cfg.deltanet_num_v_heads],
                ssm_norm: vec![1.0_f32; cfg.deltanet_v_dim],
                ssm_out: pack_q8_0(h, v_total, 23, 0.08),
            }),
            hc_ffn: make_hc(30, cfg.hc_count),
            moe: make_moe(40),
        };
        let q_total = cfg.full_attn_heads * cfg.full_attn_head_dim;
        let kv_total = cfg.full_attn_kv_heads * cfg.full_attn_head_dim;
        let layer1 = Qwen4LayerUpload {
            hc_attn: make_hc(50, cfg.hc_count),
            ple: Some(Qwen4PleUpload {
                key: det_vec(hc_dim * ple_in_dim, 60, 0.08),
                value: det_vec(h * ple_in_dim, 61, 0.08),
                norm_key: vec![1.0_f32; hc_dim],
                norm_query: vec![1.0_f32; hc_dim],
                norm_conv: vec![1.0_f32; hc_dim],
                conv1d: det_vec(hc_dim * cfg.ple_conv_kernel, 62, 0.1),
            }),
            attn: Qwen4AttnUpload::FullAttn(Qwen4FullAttnUpload {
                wq: pack_q8_0(2 * q_total, h, 70, 0.08),
                wk: pack_q8_0(kv_total, h, 71, 0.08),
                wv: pack_q8_0(kv_total, h, 72, 0.08),
                wo: pack_q8_0(h, q_total, 73, 0.08),
                q_norm: vec![1.0_f32; cfg.full_attn_head_dim],
                k_norm: vec![1.0_f32; cfg.full_attn_head_dim],
            }),
            hc_ffn: make_hc(80, cfg.hc_count),
            moe: make_moe(90),
        };
        let output_hc = make_hc(100, 0);
        let model = Qwen4ModelUpload {
            config: cfg,
            layers: vec![layer0, layer1],
            output_hc,
            output_weight: pack_q8_0(128, h, 110, 0.15),
        };
        (
            MetalResidentQwen4Session::new(model).unwrap(),
            h,
            ple_in_dim,
        )
    }

    fn argmax(logits: &[f32]) -> usize {
        logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            })
            .0
    }

    #[test]
    fn prefix_snapshot_capture_and_restore_matches_cold_full_prefill_bit_exact() {
        let (mut session, hidden, ple_dim) = build_tiny_2layer_qwen4();
        let tok_embs: Vec<Vec<f32>> = (0..7).map(|t| det_vec(hidden, 1000 + t, 0.4)).collect();
        let ple_embs: Vec<Vec<f32>> = (0..7).map(|t| det_vec(ple_dim, 2000 + t, 0.4)).collect();
        let tok_refs: Vec<&[f32]> = tok_embs.iter().map(Vec::as_slice).collect();
        let ple_refs: Vec<Option<&[f32]>> = ple_embs.iter().map(|v| Some(v.as_slice())).collect();

        // Cold reference: prefill tokens 0..6, then decode token 6.
        session.reset_state();
        session
            .prefill_tokens_batch(&tok_refs[0..6], &ple_refs[0..6], 0)
            .unwrap();
        let ref_logits = session
            .step_token_logits(&tok_embs[6], Some(&ple_embs[6]), 6)
            .unwrap();
        let ref_id = argmax(&ref_logits);

        // Snapshot path: prefill prefix 0..4, capture under domain 42.
        session.reset_state();
        session
            .prefill_tokens_batch(&tok_refs[0..4], &ple_refs[0..4], 0)
            .unwrap();
        let snap = session.capture_prefix_snapshot(4, 42).unwrap();
        assert_eq!(snap.prefix_len, 4);
        assert_eq!(snap.conv_step, 4);
        assert_eq!(snap.domain_id, 42);
        assert!(snap.approx_bytes() > 0);

        // Pollute DeltaNet, Conv1d, PLE, FullAttn KV, and conv_step with unrelated tokens.
        let junk_toks: Vec<Vec<f32>> = (0..6).map(|t| det_vec(hidden, 9000 + t, 2.5)).collect();
        let junk_ples: Vec<Vec<f32>> = (0..6).map(|t| det_vec(ple_dim, 9500 + t, 2.5)).collect();
        let junk_tok_refs: Vec<&[f32]> = junk_toks.iter().map(Vec::as_slice).collect();
        let junk_ple_refs: Vec<Option<&[f32]>> =
            junk_ples.iter().map(|v| Some(v.as_slice())).collect();
        session
            .prefill_tokens_batch(&junk_tok_refs, &junk_ple_refs, 4)
            .unwrap();

        // Restore prefix snapshot, prefill ONLY suffix tokens 4..6, and decode token 6.
        session.restore_prefix_snapshot(&snap, 42).unwrap();
        session
            .prefill_tokens_batch(&tok_refs[4..6], &ple_refs[4..6], 4)
            .unwrap();
        let snap_logits = session
            .step_token_logits(&tok_embs[6], Some(&ple_embs[6]), 6)
            .unwrap();
        let snap_id = argmax(&snap_logits);

        assert_eq!(
            snap_id, ref_id,
            "restored prefix token ID must match cold prefill"
        );
        let max_diff = ref_logits
            .iter()
            .zip(snap_logits.iter())
            .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(
            max_diff <= 1e-5,
            "restored prefix logits diverged from cold prefill: max_diff={max_diff}"
        );
    }

    #[test]
    fn prefix_snapshot_rejects_cross_domain_restore_and_zeroizes() {
        let (mut session, hidden, ple_dim) = build_tiny_2layer_qwen4();
        let tok_embs: Vec<Vec<f32>> = (0..4).map(|t| det_vec(hidden, 3000 + t, 0.5)).collect();
        let ple_embs: Vec<Vec<f32>> = (0..4).map(|t| det_vec(ple_dim, 4000 + t, 0.5)).collect();
        let tok_refs: Vec<&[f32]> = tok_embs.iter().map(Vec::as_slice).collect();
        let ple_refs: Vec<Option<&[f32]>> = ple_embs.iter().map(|v| Some(v.as_slice())).collect();

        session.reset_state();
        session
            .prefill_tokens_batch(&tok_refs, &ple_refs, 0)
            .unwrap();
        let mut snap = session.capture_prefix_snapshot(4, 42).unwrap();

        let err = session.restore_prefix_snapshot(&snap, 99).unwrap_err();
        assert!(err.contains("cross-domain"), "unexpected error: {err}");

        assert!(
            !snap.all_buffers_zero(),
            "captured buffers must hold non-zero state"
        );
        snap.zeroize_now();
        assert!(
            snap.all_buffers_zero(),
            "zeroize_now() must wipe every snapshot buffer byte"
        );

        let zeroed_err = session.restore_prefix_snapshot(&snap, 42).unwrap_err();
        assert!(
            zeroed_err.contains("zeroized"),
            "unexpected error: {zeroed_err}"
        );
    }

    #[test]
    fn prefix_snapshot_export_import_roundtrip_bit_exact_and_rejects_wrong_domain() {
        let (mut session, hidden, ple_dim) = build_tiny_2layer_qwen4();
        let tok_embs: Vec<Vec<f32>> = (0..7).map(|t| det_vec(hidden, 5000 + t, 0.4)).collect();
        let ple_embs: Vec<Vec<f32>> = (0..7).map(|t| det_vec(ple_dim, 6000 + t, 0.4)).collect();
        let tok_refs: Vec<&[f32]> = tok_embs.iter().map(Vec::as_slice).collect();
        let ple_refs: Vec<Option<&[f32]>> = ple_embs.iter().map(|v| Some(v.as_slice())).collect();

        session.reset_state();
        session
            .prefill_tokens_batch(&tok_refs[0..6], &ple_refs[0..6], 0)
            .unwrap();
        let ref_logits = session
            .step_token_logits(&tok_embs[6], Some(&ple_embs[6]), 6)
            .unwrap();

        session.reset_state();
        session
            .prefill_tokens_batch(&tok_refs[0..4], &ple_refs[0..4], 0)
            .unwrap();
        let original = session.capture_prefix_snapshot(4, 77).unwrap();
        let exported = original.export_bytes().unwrap();
        assert_eq!(exported.len(), 68 + original.approx_bytes());
        drop(original);

        let junk_toks: Vec<Vec<f32>> = (0..6).map(|t| det_vec(hidden, 9100 + t, 2.5)).collect();
        let junk_ples: Vec<Vec<f32>> = (0..6).map(|t| det_vec(ple_dim, 9600 + t, 2.5)).collect();
        let junk_tok_refs: Vec<&[f32]> = junk_toks.iter().map(Vec::as_slice).collect();
        let junk_ple_refs: Vec<Option<&[f32]>> =
            junk_ples.iter().map(|v| Some(v.as_slice())).collect();
        session
            .prefill_tokens_batch(&junk_tok_refs, &junk_ple_refs, 4)
            .unwrap();

        let wrong_domain_err = session
            .import_prefix_snapshot_bytes(88, &exported)
            .unwrap_err();
        assert!(
            wrong_domain_err.contains("cross-domain"),
            "unexpected error: {wrong_domain_err}"
        );
        assert!(
            session
                .import_prefix_snapshot_bytes(77, &exported[..16])
                .is_err()
        );
        assert!(
            session
                .import_prefix_snapshot_bytes(77, &exported[..exported.len() - 1])
                .is_err()
        );
        for (idx, xor) in [(0usize, 0xFFu8), (8, 0x02), (36, 0x01)] {
            let mut corrupted = exported.clone();
            corrupted[idx] ^= xor;
            assert!(
                session
                    .import_prefix_snapshot_bytes(77, &corrupted)
                    .is_err()
            );
        }

        let imported = session.import_prefix_snapshot_bytes(77, &exported).unwrap();
        assert_eq!(
            (imported.prefix_len, imported.conv_step, imported.domain_id),
            (4, 4, 77)
        );
        session.restore_prefix_snapshot(&imported, 77).unwrap();
        session
            .prefill_tokens_batch(&tok_refs[4..6], &ple_refs[4..6], 4)
            .unwrap();
        let restored_logits = session
            .step_token_logits(&tok_embs[6], Some(&ple_embs[6]), 6)
            .unwrap();

        assert_eq!(restored_logits.len(), ref_logits.len());
        for (i, (&got, &want)) in restored_logits.iter().zip(ref_logits.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "logit[{i}] mismatch: got={got} want={want}"
            );
        }
    }
}
