//! Device-resident KV cache and causal short-convolution state (`RocmInkling2DeviceKvState`)
//! for `Inkling-2` on AMD ROCm GPUs: 40 SWA 1024-token ring slots + 8 global growable 1M-baseline
//! paged slots + 4 per-slot short-convolution histories + atomic prefix/cancellation snapshots.

use std::sync::Arc;
use tensvode_core_error::{CoreError, CoreResult};

use crate::RocmBackendHandle;
use crate::hip_ffi::DynamicHipDriver;
use crate::hip_memory::HipDeviceBuffer;
use crate::rocm_inkling2_kernels::{ROCM_INKLING2_CONTEXT_BASELINE_1M, RocmInkling2ModelSpec};

const DEFAULT_INITIAL_GLOBAL_KV_CAP: usize = 128;

#[derive(Clone, Debug, PartialEq)]
struct SlotHostSnapshot {
    is_swa: bool,
    cached_len: usize,
    ring_cursor: usize,
    k_bytes: Vec<u8>,
    v_bytes: Vec<u8>,
    pos_bytes: Vec<u8>,
    k_conv_bytes: Vec<u8>,
    v_conv_bytes: Vec<u8>,
    attn_post_bytes: Vec<u8>,
    ffn_post_bytes: Vec<u8>,
}

/// Immutable checkpoint snapshot of [`RocmInkling2DeviceKvState`] used for prefix-cache reuse
/// and atomic mid-stream cancellation rollback.
#[derive(Clone, Debug, PartialEq)]
pub struct RocmInkling2KvSnapshot {
    pos: usize,
    context_limit: usize,
    kv_epoch: u64,
    kv_dim: usize,
    hidden_size: usize,
    hist_len: usize,
    slots: Vec<SlotHostSnapshot>,
}

impl RocmInkling2KvSnapshot {
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    #[must_use]
    pub const fn kv_epoch(&self) -> u64 {
        self.kv_epoch
    }
}

#[cfg(unix)]
#[derive(Debug)]
pub(crate) struct RocmDeviceKvSlot {
    pub(crate) is_swa: bool,
    pub(crate) capacity: usize,
    pub(crate) cached_len: usize,
    pub(crate) ring_cursor: usize,
    pub(crate) d_k_cache: HipDeviceBuffer,
    pub(crate) d_v_cache: HipDeviceBuffer,
    pub(crate) d_pos_cache: HipDeviceBuffer,
    pub(crate) d_k_conv_hist: Option<HipDeviceBuffer>,
    pub(crate) d_v_conv_hist: Option<HipDeviceBuffer>,
    pub(crate) d_attn_post_hist: Option<HipDeviceBuffer>,
    pub(crate) d_ffn_post_hist: Option<HipDeviceBuffer>,
}

/// Device-resident 48-slot KV + short-convolution state (`40` SWA ring slots + `8` global 1M slots
/// on standard 24-layer 3-pass `Inkling-2`).
#[cfg(unix)]
#[derive(Debug)]
pub struct RocmInkling2DeviceKvState {
    driver: Arc<DynamicHipDriver>,
    ordinal: u16,
    kv_dim: usize,
    hidden_size: usize,
    hist_len: usize,
    sliding_window_size: usize,
    context_limit: usize,
    pos: usize,
    kv_epoch: u64,
    pub(crate) slots: Vec<RocmDeviceKvSlot>,
}

#[cfg(unix)]
impl RocmInkling2DeviceKvState {
    /// Allocates device KV + short-conv buffers enforcing the 1M (`1,048,576`) context baseline.
    pub fn new_1m_baseline(
        backend: &RocmBackendHandle,
        spec: &RocmInkling2ModelSpec,
        layer_is_swa: &[bool],
    ) -> CoreResult<Self> {
        Self::new_with_limits(
            backend,
            spec,
            layer_is_swa,
            DEFAULT_INITIAL_GLOBAL_KV_CAP,
            ROCM_INKLING2_CONTEXT_BASELINE_1M,
        )
    }

    /// Allocates device KV + short-conv buffers with explicit `initial_global_cap` and `context_limit`.
    pub fn new_with_limits(
        backend: &RocmBackendHandle,
        spec: &RocmInkling2ModelSpec,
        layer_is_swa: &[bool],
        initial_global_cap: usize,
        context_limit: usize,
    ) -> CoreResult<Self> {
        spec.validate()?;
        if layer_is_swa.len() != spec.num_hidden_layers {
            return Err(CoreError::InvalidLayout(
                "layer_is_swa length must match spec.num_hidden_layers",
            ));
        }
        if context_limit == 0 {
            return Err(CoreError::Config("KV context_limit must be non-zero"));
        }
        let drv = Arc::clone(backend.live_driver()?);
        let ordinal = backend.device_ordinal();
        let kv_dim = spec.kv_dim();
        let hidden_size = spec.hidden_size;
        let hist_len = spec.sconv_kernel_size.saturating_sub(1);
        let swa_win = spec.sliding_window_size.max(1);
        let init_glob = initial_global_cap.max(16).min(context_limit);

        let n_phys = spec.num_hidden_layers;
        let start = spec.loop_start.min(n_phys);
        let end = spec.loop_end.min(n_phys);
        let core_len = end.saturating_sub(start);
        let n_slots = spec.effective_slot_count();

        let mut slots = Vec::with_capacity(n_slots);
        for slot_idx in 0..n_slots {
            let ip = if slot_idx < n_phys {
                slot_idx
            } else {
                start + (slot_idx - n_phys) % core_len.max(1)
            };
            let is_swa = layer_is_swa[ip];
            let cap = if is_swa { swa_win } else { init_glob };
            let kv_bytes = cap
                .checked_mul(kv_dim)
                .and_then(|v| v.checked_mul(4))
                .ok_or(CoreError::InvalidLayout("KV slot byte size overflow"))?;
            let mut d_k = HipDeviceBuffer::alloc(Arc::clone(&drv), ordinal, kv_bytes)?;
            let mut d_v = HipDeviceBuffer::alloc(Arc::clone(&drv), ordinal, kv_bytes)?;
            let mut d_pos = HipDeviceBuffer::alloc(Arc::clone(&drv), ordinal, cap * 4)?;
            d_k.zeroize()?;
            d_v.zeroize()?;
            d_pos.zeroize()?;

            let (d_k_conv, d_v_conv, d_attn_post, d_ffn_post) = if hist_len > 0 {
                let mut kc =
                    HipDeviceBuffer::alloc(Arc::clone(&drv), ordinal, kv_dim * hist_len * 4)?;
                let mut vc =
                    HipDeviceBuffer::alloc(Arc::clone(&drv), ordinal, kv_dim * hist_len * 4)?;
                let mut ac =
                    HipDeviceBuffer::alloc(Arc::clone(&drv), ordinal, hidden_size * hist_len * 4)?;
                let mut fc =
                    HipDeviceBuffer::alloc(Arc::clone(&drv), ordinal, hidden_size * hist_len * 4)?;
                kc.zeroize()?;
                vc.zeroize()?;
                ac.zeroize()?;
                fc.zeroize()?;
                (Some(kc), Some(vc), Some(ac), Some(fc))
            } else {
                (None, None, None, None)
            };

            slots.push(RocmDeviceKvSlot {
                is_swa,
                capacity: cap,
                cached_len: 0,
                ring_cursor: 0,
                d_k_cache: d_k,
                d_v_cache: d_v,
                d_pos_cache: d_pos,
                d_k_conv_hist: d_k_conv,
                d_v_conv_hist: d_v_conv,
                d_attn_post_hist: d_attn_post,
                d_ffn_post_hist: d_ffn_post,
            });
        }

        Ok(Self {
            driver: drv,
            ordinal,
            kv_dim,
            hidden_size,
            hist_len,
            sliding_window_size: swa_win,
            context_limit,
            pos: 0,
            kv_epoch: 1,
            slots,
        })
    }

    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    #[must_use]
    pub const fn context_limit(&self) -> usize {
        self.context_limit
    }

    #[must_use]
    pub const fn kv_epoch(&self) -> u64 {
        self.kv_epoch
    }

    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    #[must_use]
    pub fn swa_slot_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_swa).count()
    }

    #[must_use]
    pub fn global_slot_count(&self) -> usize {
        self.slots.iter().filter(|s| !s.is_swa).count()
    }

    #[must_use]
    pub fn slot_cached_len(&self, slot_idx: usize) -> Option<usize> {
        self.slots.get(slot_idx).map(|s| s.cached_len)
    }

    pub(crate) fn advance_pos(&mut self) {
        self.pos = self.pos.saturating_add(1);
    }

    /// Ensures global slot `slot_idx` has capacity for at least one more token (growing via D2D
    /// `hipMemcpy` up to `self.context_limit`), and returns `(write_slot, new_cached_len)`.
    pub(crate) fn prepare_slot_write(&mut self, slot_idx: usize) -> CoreResult<(usize, usize)> {
        if self.pos >= self.context_limit {
            return Err(CoreError::InputLengthExceeded {
                actual_tokens: self.pos + 1,
                max_window: self.context_limit,
            });
        }
        let kv_dim = self.kv_dim;
        let ordinal = self.ordinal;
        let context_limit = self.context_limit;
        let swa_win = self.sliding_window_size;
        let drv = Arc::clone(&self.driver);
        let slot = self
            .slots
            .get_mut(slot_idx)
            .ok_or(CoreError::InvalidLayout("KV slot index out of bounds"))?;

        if slot.is_swa {
            let write_slot = slot.ring_cursor % swa_win;
            slot.ring_cursor = slot.ring_cursor.saturating_add(1);
            slot.cached_len = (slot.cached_len + 1).min(swa_win);
            return Ok((write_slot, slot.cached_len));
        }

        if slot.cached_len >= slot.capacity {
            let new_cap = slot
                .capacity
                .saturating_mul(2)
                .min(context_limit)
                .max(slot.cached_len + 1);
            if new_cap > context_limit {
                return Err(CoreError::ResourceExhausted(
                    "global ROCm KV slot exceeded context_limit",
                ));
            }
            let new_kv_bytes = new_cap
                .checked_mul(kv_dim)
                .and_then(|v| v.checked_mul(4))
                .ok_or(CoreError::InvalidLayout("grown KV byte size overflow"))?;
            let mut new_k = HipDeviceBuffer::alloc(Arc::clone(&drv), ordinal, new_kv_bytes)?;
            let mut new_v = HipDeviceBuffer::alloc(Arc::clone(&drv), ordinal, new_kv_bytes)?;
            let mut new_pos = HipDeviceBuffer::alloc(Arc::clone(&drv), ordinal, new_cap * 4)?;
            new_k.zeroize()?;
            new_v.zeroize()?;
            new_pos.zeroize()?;

            let used_kv_bytes = slot.cached_len * kv_dim * 4;
            if used_kv_bytes > 0 {
                drv.memcpy_d2d_scoped(
                    ordinal,
                    new_k.device_ptr(),
                    slot.d_k_cache.device_ptr(),
                    used_kv_bytes,
                )?;
                drv.memcpy_d2d_scoped(
                    ordinal,
                    new_v.device_ptr(),
                    slot.d_v_cache.device_ptr(),
                    used_kv_bytes,
                )?;
                drv.memcpy_d2d_scoped(
                    ordinal,
                    new_pos.device_ptr(),
                    slot.d_pos_cache.device_ptr(),
                    slot.cached_len * 4,
                )?;
            }
            slot.d_k_cache = new_k;
            slot.d_v_cache = new_v;
            slot.d_pos_cache = new_pos;
            slot.capacity = new_cap;
        }

        let write_slot = slot.cached_len;
        slot.cached_len += 1;
        Ok((write_slot, slot.cached_len))
    }

    /// Resets position, ring cursors, and all device short-convolution histories cleanly.
    pub fn reset(&mut self) -> CoreResult<()> {
        for slot in &mut self.slots {
            slot.cached_len = 0;
            slot.ring_cursor = 0;
            if let Some(ref mut b) = slot.d_k_conv_hist {
                b.zeroize()?;
            }
            if let Some(ref mut b) = slot.d_v_conv_hist {
                b.zeroize()?;
            }
            if let Some(ref mut b) = slot.d_attn_post_hist {
                b.zeroize()?;
            }
            if let Some(ref mut b) = slot.d_ffn_post_hist {
                b.zeroize()?;
            }
        }
        self.pos = 0;
        self.kv_epoch = self.kv_epoch.saturating_add(1);
        Ok(())
    }

    /// Captures a complete checkpoint of all 48 KV + short-conv device slots for prefix caching or
    /// atomic cancellation rollback.
    pub fn clone_state(&self) -> CoreResult<RocmInkling2KvSnapshot> {
        let mut snaps = Vec::with_capacity(self.slots.len());
        for s in &self.slots {
            let active_kv_bytes = s.cached_len * self.kv_dim * 4;
            let mut k_bytes = vec![0_u8; active_kv_bytes];
            let mut v_bytes = vec![0_u8; active_kv_bytes];
            let mut pos_bytes = vec![0_u8; s.cached_len * 4];
            if active_kv_bytes > 0 {
                s.d_k_cache.copy_to_host(&mut k_bytes)?;
                s.d_v_cache.copy_to_host(&mut v_bytes)?;
                s.d_pos_cache.copy_to_host(&mut pos_bytes)?;
            }
            let read_opt = |opt: &Option<HipDeviceBuffer>| -> CoreResult<Vec<u8>> {
                match opt {
                    Some(buf) => {
                        let mut v = vec![0_u8; buf.byte_len()];
                        buf.copy_to_host(&mut v)?;
                        Ok(v)
                    }
                    None => Ok(Vec::new()),
                }
            };
            snaps.push(SlotHostSnapshot {
                is_swa: s.is_swa,
                cached_len: s.cached_len,
                ring_cursor: s.ring_cursor,
                k_bytes,
                v_bytes,
                pos_bytes,
                k_conv_bytes: read_opt(&s.d_k_conv_hist)?,
                v_conv_bytes: read_opt(&s.d_v_conv_hist)?,
                attn_post_bytes: read_opt(&s.d_attn_post_hist)?,
                ffn_post_bytes: read_opt(&s.d_ffn_post_hist)?,
            });
        }
        Ok(RocmInkling2KvSnapshot {
            pos: self.pos,
            context_limit: self.context_limit,
            kv_epoch: self.kv_epoch,
            kv_dim: self.kv_dim,
            hidden_size: self.hidden_size,
            hist_len: self.hist_len,
            slots: snaps,
        })
    }

    /// Validates `snapshot` compatibility BEFORE mutating any device buffer, then restores all
    /// KV and short-conv slots atomically.
    pub fn restore_state(&mut self, snapshot: &RocmInkling2KvSnapshot) -> CoreResult<()> {
        if snapshot.kv_dim != self.kv_dim
            || snapshot.hidden_size != self.hidden_size
            || snapshot.hist_len != self.hist_len
            || snapshot.slots.len() != self.slots.len()
            || snapshot.pos > self.context_limit
        {
            return Err(CoreError::InvalidLayout(
                "RocmInkling2KvSnapshot geometry or context_limit incompatible with KV state",
            ));
        }
        for (dst, src) in self.slots.iter().zip(snapshot.slots.iter()) {
            if dst.is_swa != src.is_swa
                || src.k_bytes.len() != src.cached_len * self.kv_dim * 4
                || src.v_bytes.len() != src.cached_len * self.kv_dim * 4
                || src.pos_bytes.len() != src.cached_len * 4
            {
                return Err(CoreError::InvalidLayout(
                    "RocmInkling2KvSnapshot slot payload corrupted or mismatched",
                ));
            }
            if dst.is_swa && src.cached_len > dst.capacity {
                return Err(CoreError::InvalidLayout(
                    "RocmInkling2KvSnapshot SWA cached_len exceeds ring capacity",
                ));
            }
        }

        // Pre-allocate any larger global buffers before mutating existing slot metadata.
        for (idx, src) in snapshot.slots.iter().enumerate() {
            if !self.slots[idx].is_swa && src.cached_len > self.slots[idx].capacity {
                let new_cap = src.cached_len.next_power_of_two().min(self.context_limit);
                let kv_bytes = new_cap * self.kv_dim * 4;
                let mut nk =
                    HipDeviceBuffer::alloc(Arc::clone(&self.driver), self.ordinal, kv_bytes)?;
                let mut nv =
                    HipDeviceBuffer::alloc(Arc::clone(&self.driver), self.ordinal, kv_bytes)?;
                let mut np =
                    HipDeviceBuffer::alloc(Arc::clone(&self.driver), self.ordinal, new_cap * 4)?;
                nk.zeroize()?;
                nv.zeroize()?;
                np.zeroize()?;
                self.slots[idx].d_k_cache = nk;
                self.slots[idx].d_v_cache = nv;
                self.slots[idx].d_pos_cache = np;
                self.slots[idx].capacity = new_cap;
            }
        }

        for (dst, src) in self.slots.iter_mut().zip(snapshot.slots.iter()) {
            if src.cached_len > 0 {
                dst.d_k_cache.copy_from_host(&src.k_bytes)?;
                dst.d_v_cache.copy_from_host(&src.v_bytes)?;
                dst.d_pos_cache.copy_from_host(&src.pos_bytes)?;
            }
            let write_opt = |opt: &mut Option<HipDeviceBuffer>, raw: &[u8]| -> CoreResult<()> {
                if let Some(buf) = opt
                    && !raw.is_empty()
                {
                    buf.copy_from_host(raw)?;
                }
                Ok(())
            };
            write_opt(&mut dst.d_k_conv_hist, &src.k_conv_bytes)?;
            write_opt(&mut dst.d_v_conv_hist, &src.v_conv_bytes)?;
            write_opt(&mut dst.d_attn_post_hist, &src.attn_post_bytes)?;
            write_opt(&mut dst.d_ffn_post_hist, &src.ffn_post_bytes)?;
            dst.cached_len = src.cached_len;
            dst.ring_cursor = src.ring_cursor;
        }
        self.pos = snapshot.pos;
        self.kv_epoch = self.kv_epoch.saturating_add(1);
        Ok(())
    }
}
