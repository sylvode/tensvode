//! WebRTC-friendly 3-Zone Logical KV Cache Manager (`T4.1`), anchored to the global
//! `1M` (`1,048,576`) context baseline.
//!
//! Partitions a continuous logical KV sequence into three strict zones:
//! - **Zone A (Pinned Anchor)**: System prompt, tool schemas, policy, and goal (`[0..zone_a_len)`),
//!   pinned in L1 prefix cache with [`SlotPinState::PinnedSinkOrLocal`] and never evicted or mutated
//!   by ephemeral perception updates (compatible with `attn.sink_calibrate.v1`).
//! - **Zone B (Committed Semantic History)**: Append-only committed conversation turns and action
//!   summaries (`[zone_a_len..zone_a_len + zone_b_len)`), never mutated by Zone C rewrites.
//! - **Zone C (Ephemeral Perception Ring)**: Live perception ticks tagged by monotonically
//!   increasing `frame_rev: u64` (`[zone_c_start..zone_c_start + zone_c_len)`). When a new
//!   `frame_rev` supersedes previous frames, Zone C performs **O(1) rollback and in-place
//!   overwrite** at `zone_c_start`, keeping logical and physical KV length strictly bounded `O(1)`
//!   across arbitrarily long WebRTC/real-time sessions!

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_model_ir::sha256_hex;

use crate::SlotPinState;

/// Global 1M (`1,048,576`) baseline context window enforced by the 3-Zone KV manager.
pub const THREE_ZONE_KV_BASELINE_1M: usize = 1_048_576;

/// Logical zone classification inside [`ThreeZoneKvCacheManager`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvZoneKind {
    /// Pinned anchor prefix (system prompt / tools / policy / goal; never evicted).
    ZoneAPinnedAnchor,
    /// Append-only committed semantic history / action summaries.
    ZoneBCommittedHistory,
    /// Ephemeral perception ring overwritten in O(1) on new `frame_rev`.
    ZoneCEphemeralRing,
}

/// Configuration for [`ThreeZoneKvCacheManager`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreeZoneKvConfig {
    /// Maximum total logical context tokens (anchored to `>= 1,048,576` by default).
    pub max_context_tokens: usize,
    /// Hard upper bound on Zone C ephemeral perception tokens (`O(1)` ring ceiling).
    pub max_zone_c_tokens: usize,
    /// Width in floats per KV token slot (e.g., `num_kv_heads * head_dim`, `>= 1`).
    pub kv_stride: usize,
    /// Optional `attn.sink_calibrate.v1` pinned prefix token count inside Zone A.
    pub sink_prefix_tokens: usize,
}

impl ThreeZoneKvConfig {
    /// Creates a 1M-baseline 3-Zone KV configuration.
    #[must_use]
    pub const fn new_1m_baseline(max_zone_c_tokens: usize, kv_stride: usize) -> Self {
        Self {
            max_context_tokens: THREE_ZONE_KV_BASELINE_1M,
            max_zone_c_tokens,
            kv_stride,
            sink_prefix_tokens: 4,
        }
    }

    pub fn validate(&self) -> CoreResult<()> {
        if self.max_context_tokens == 0 || self.kv_stride == 0 || self.max_zone_c_tokens == 0 {
            return Err(CoreError::Config(
                "ThreeZoneKvConfig requires max_context_tokens, max_zone_c_tokens, and kv_stride >= 1",
            ));
        }
        if self.max_zone_c_tokens > self.max_context_tokens {
            return Err(CoreError::Config(
                "max_zone_c_tokens cannot exceed max_context_tokens",
            ));
        }
        Ok(())
    }
}

/// Telemetry returned by an O(1) Zone C perception rewrite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZoneCRewriteReceipt {
    pub frame_rev: u64,
    pub rolled_back_tokens: usize,
    pub written_tokens: usize,
    pub zone_a_len: usize,
    pub zone_b_len: usize,
    pub zone_c_len: usize,
    pub total_logical_len: usize,
    pub rebind_epoch: u64,
    pub total_rewrites: u64,
}

/// WebRTC-ready 3-Zone Logical KV Cache Manager with O(1) Zone C rollback/overwrite and
/// cryptographic Zone A / Zone B immutability verification.
#[derive(Clone, Debug)]
pub struct ThreeZoneKvCacheManager {
    config: ThreeZoneKvConfig,
    zone_a_len: usize,
    zone_b_len: usize,
    zone_c_len: usize,
    zone_a_pin: SlotPinState,
    active_frame_rev: u64,
    rebind_epoch: u64,
    zone_c_rewrites: u64,
    /// Contiguous logical token IDs `[Zone A | Zone B | Zone C]`.
    tokens: Vec<TokenId>,
    /// Contiguous K vectors `[total_len * kv_stride]`.
    k_buf: Vec<f32>,
    /// Contiguous V vectors `[total_len * kv_stride]`.
    v_buf: Vec<f32>,
}

impl ThreeZoneKvCacheManager {
    /// Creates an empty 3-Zone KV manager anchored to `config`.
    pub fn new(config: ThreeZoneKvConfig) -> CoreResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            zone_a_len: 0,
            zone_b_len: 0,
            zone_c_len: 0,
            zone_a_pin: SlotPinState::PinnedSinkOrLocal,
            active_frame_rev: 0,
            rebind_epoch: 1,
            zone_c_rewrites: 0,
            tokens: Vec::new(),
            k_buf: Vec::new(),
            v_buf: Vec::new(),
        })
    }

    #[must_use]
    pub const fn config(&self) -> &ThreeZoneKvConfig {
        &self.config
    }

    #[must_use]
    pub const fn zone_a_len(&self) -> usize {
        self.zone_a_len
    }

    #[must_use]
    pub const fn zone_b_len(&self) -> usize {
        self.zone_b_len
    }

    #[must_use]
    pub const fn zone_c_len(&self) -> usize {
        self.zone_c_len
    }

    #[must_use]
    pub const fn zone_c_start(&self) -> usize {
        self.zone_a_len + self.zone_b_len
    }

    #[must_use]
    pub const fn total_logical_len(&self) -> usize {
        self.zone_a_len + self.zone_b_len + self.zone_c_len
    }

    #[must_use]
    pub const fn active_frame_rev(&self) -> u64 {
        self.active_frame_rev
    }

    #[must_use]
    pub const fn rebind_epoch(&self) -> u64 {
        self.rebind_epoch
    }

    #[must_use]
    pub const fn zone_c_rewrites(&self) -> u64 {
        self.zone_c_rewrites
    }

    #[must_use]
    pub const fn zone_a_pin_state(&self) -> SlotPinState {
        self.zone_a_pin
    }

    /// Initializes or replaces **Zone A (Pinned Anchor)** before Zone B/C are populated.
    /// Locks Zone A with [`SlotPinState::PinnedSinkOrLocal`] so it is never evicted.
    pub fn pin_zone_a_anchor(
        &mut self,
        tokens: &[TokenId],
        k_values: &[f32],
        v_values: &[f32],
    ) -> CoreResult<()> {
        if self.zone_b_len != 0 || self.zone_c_len != 0 {
            return Err(CoreError::Config(
                "Zone A anchor can only be pinned before Zone B/C tokens exist (or after reset)",
            ));
        }
        self.validate_kv_slice(tokens.len(), k_values, v_values)?;
        if tokens.len() + self.config.max_zone_c_tokens > self.config.max_context_tokens {
            return Err(CoreError::ResourceExhausted(
                "Zone A anchor leaves insufficient headroom for Zone C within max_context_tokens",
            ));
        }
        self.tokens.clear();
        self.k_buf.clear();
        self.v_buf.clear();
        self.tokens.extend_from_slice(tokens);
        self.k_buf.extend_from_slice(k_values);
        self.v_buf.extend_from_slice(v_values);
        self.zone_a_len = tokens.len();
        self.zone_a_pin = SlotPinState::PinnedSinkOrLocal;
        self.rebind_epoch = self.rebind_epoch.saturating_add(1);
        Ok(())
    }

    /// Appends committed semantic history / action summary tokens into **Zone B**.
    /// Any active ephemeral Zone C payload is cleanly dropped (O(1) rollback) so Zone B remains
    /// strictly contiguous immediately after Zone A.
    pub fn commit_to_zone_b(
        &mut self,
        tokens: &[TokenId],
        k_values: &[f32],
        v_values: &[f32],
    ) -> CoreResult<usize> {
        self.validate_kv_slice(tokens.len(), k_values, v_values)?;
        let new_committed_len = self.zone_a_len + self.zone_b_len + tokens.len();
        if new_committed_len + self.config.max_zone_c_tokens > self.config.max_context_tokens {
            return Err(CoreError::ResourceExhausted(
                "Zone B commit would exceed max_context_tokens headroom",
            ));
        }
        // Drop ephemeral Zone C before appending to Zone B so Zone A | Zone B stays contiguous.
        let cut_tokens = self.zone_a_len + self.zone_b_len;
        let cut_floats = cut_tokens * self.config.kv_stride;
        self.tokens.truncate(cut_tokens);
        self.k_buf.truncate(cut_floats);
        self.v_buf.truncate(cut_floats);
        self.zone_c_len = 0;

        self.tokens.extend_from_slice(tokens);
        self.k_buf.extend_from_slice(k_values);
        self.v_buf.extend_from_slice(v_values);
        self.zone_b_len += tokens.len();
        self.rebind_epoch = self.rebind_epoch.saturating_add(1);
        Ok(self.zone_b_len)
    }

    /// Performs **O(1) rollback & in-place overwrite** of **Zone C (Ephemeral Perception Ring)**
    /// for incoming `frame_rev`.
    ///
    /// - Rejects stale `frame_rev <= active_frame_rev` (stale frame protection).
    /// - Never touches a single byte of Zone A or Zone B!
    /// - Keeps total logical KV length strictly bounded `<= zone_a_len + zone_b_len + max_zone_c_tokens`.
    pub fn overwrite_zone_c_ephemeral(
        &mut self,
        frame_rev: u64,
        tokens: &[TokenId],
        k_values: &[f32],
        v_values: &[f32],
    ) -> CoreResult<ZoneCRewriteReceipt> {
        if frame_rev == 0 || frame_rev <= self.active_frame_rev {
            return Err(CoreError::Config(
                "stale or non-monotonic frame_rev rejected by Zone C ephemeral ring",
            ));
        }
        self.validate_kv_slice(tokens.len(), k_values, v_values)?;
        if tokens.len() > self.config.max_zone_c_tokens {
            return Err(CoreError::ResourceExhausted(
                "ephemeral perception tick exceeds max_zone_c_tokens O(1) bound",
            ));
        }
        let zone_c_start = self.zone_c_start();
        if zone_c_start + tokens.len() > self.config.max_context_tokens {
            return Err(CoreError::ResourceExhausted(
                "Zone C write would exceed max_context_tokens",
            ));
        }

        // O(1) logical & backing-buffer rollback to `zone_c_start` (Zone A & Zone B untouched!).
        let rolled_back = self.zone_c_len;
        let cut_floats = zone_c_start * self.config.kv_stride;
        self.tokens.truncate(zone_c_start);
        self.k_buf.truncate(cut_floats);
        self.v_buf.truncate(cut_floats);

        self.tokens.extend_from_slice(tokens);
        self.k_buf.extend_from_slice(k_values);
        self.v_buf.extend_from_slice(v_values);
        self.zone_c_len = tokens.len();
        self.active_frame_rev = frame_rev;
        self.rebind_epoch = self.rebind_epoch.saturating_add(1);
        self.zone_c_rewrites = self.zone_c_rewrites.saturating_add(1);

        Ok(ZoneCRewriteReceipt {
            frame_rev,
            rolled_back_tokens: rolled_back,
            written_tokens: tokens.len(),
            zone_a_len: self.zone_a_len,
            zone_b_len: self.zone_b_len,
            zone_c_len: self.zone_c_len,
            total_logical_len: self.total_logical_len(),
            rebind_epoch: self.rebind_epoch,
            total_rewrites: self.zone_c_rewrites,
        })
    }

    /// Returns exact read-only slices for `(tokens, k_buf, v_buf)` of Zone A.
    #[must_use]
    pub fn zone_a_slices(&self) -> (&[TokenId], &[f32], &[f32]) {
        let f_end = self.zone_a_len * self.config.kv_stride;
        (
            &self.tokens[..self.zone_a_len],
            &self.k_buf[..f_end],
            &self.v_buf[..f_end],
        )
    }

    /// Returns exact read-only slices for `(tokens, k_buf, v_buf)` of Zone B.
    #[must_use]
    pub fn zone_b_slices(&self) -> (&[TokenId], &[f32], &[f32]) {
        let t_start = self.zone_a_len;
        let t_end = t_start + self.zone_b_len;
        let f_start = t_start * self.config.kv_stride;
        let f_end = t_end * self.config.kv_stride;
        (
            &self.tokens[t_start..t_end],
            &self.k_buf[f_start..f_end],
            &self.v_buf[f_start..f_end],
        )
    }

    /// Returns exact read-only slices for `(tokens, k_buf, v_buf)` of Zone C.
    #[must_use]
    pub fn zone_c_slices(&self) -> (&[TokenId], &[f32], &[f32]) {
        let t_start = self.zone_c_start();
        let f_start = t_start * self.config.kv_stride;
        (
            &self.tokens[t_start..],
            &self.k_buf[f_start..],
            &self.v_buf[f_start..],
        )
    }

    /// Computes a deterministic bit-exact SHA-256 digest over Zone A + Zone B (`tokens`, `K`, `V`).
    #[must_use]
    pub fn zone_ab_bit_exact_sha256(&self) -> String {
        let t_end = self.zone_a_len + self.zone_b_len;
        let f_end = t_end * self.config.kv_stride;
        let mut raw = Vec::with_capacity(t_end * 4 + f_end * 8);
        for t in &self.tokens[..t_end] {
            raw.extend_from_slice(&t.0.to_le_bytes());
        }
        for &v in &self.k_buf[..f_end] {
            raw.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.v_buf[..f_end] {
            raw.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        sha256_hex(&raw)
    }

    fn validate_kv_slice(
        &self,
        num_tokens: usize,
        k_values: &[f32],
        v_values: &[f32],
    ) -> CoreResult<()> {
        let expected = num_tokens.saturating_mul(self.config.kv_stride);
        if k_values.len() != expected || v_values.len() != expected {
            return Err(CoreError::InvalidLayout(
                "KV slice length does not match num_tokens * kv_stride",
            ));
        }
        if !k_values.iter().all(|v| v.is_finite()) || !v_values.iter().all(|v| v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite value in KV cache slice",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn mk_kv(tokens: usize, stride: usize, seed: f32) -> (Vec<TokenId>, Vec<f32>, Vec<f32>) {
        let tids: Vec<TokenId> = (0..tokens)
            .map(|i| TokenId(((i as u32) + (seed as u32) * 17) % 32_000))
            .collect();
        let k: Vec<f32> = (0..tokens * stride)
            .map(|i| ((i as f32) * 0.03 + seed).sin())
            .collect();
        let v: Vec<f32> = (0..tokens * stride)
            .map(|i| ((i as f32) * 0.05 + seed).cos())
            .collect();
        (tids, k, v)
    }

    #[test]
    fn t4_three_zone_kv_100_zone_c_rewrites_keep_zone_ab_bit_exact_and_length_o1_bounded() {
        let stride = 8_usize;
        let max_zone_c = 16_usize;
        let cfg = ThreeZoneKvConfig::new_1m_baseline(max_zone_c, stride);
        assert_eq!(cfg.max_context_tokens, THREE_ZONE_KV_BASELINE_1M);
        let mut mgr = ThreeZoneKvCacheManager::new(cfg).unwrap();

        // 1. Pin Zone A (12 tokens) & commit Zone B (10 tokens)
        let (ta, ka, va) = mk_kv(12, stride, 1.0);
        mgr.pin_zone_a_anchor(&ta, &ka, &va).unwrap();
        assert_eq!(mgr.zone_a_pin_state(), SlotPinState::PinnedSinkOrLocal);

        let (tb, kb, vb) = mk_kv(10, stride, 2.0);
        mgr.commit_to_zone_b(&tb, &kb, &vb).unwrap();

        let ab_digest_before = mgr.zone_ab_bit_exact_sha256();
        let (a_t0, a_k0, a_v0) = (
            mgr.zone_a_slices().0.to_vec(),
            mgr.zone_a_slices().1.to_vec(),
            mgr.zone_a_slices().2.to_vec(),
        );
        let (b_t0, b_k0, b_v0) = (
            mgr.zone_b_slices().0.to_vec(),
            mgr.zone_b_slices().1.to_vec(),
            mgr.zone_b_slices().2.to_vec(),
        );

        // 2. Execute 100 consecutive Zone C ephemeral perception rewrites (`frame_rev = 1..=100`)
        for rev in 1_u64..=100 {
            let c_len = ((rev as usize) % max_zone_c).max(1);
            let (tc, kc, vc) = mk_kv(c_len, stride, (rev as f32) * 0.1);
            let rec = mgr.overwrite_zone_c_ephemeral(rev, &tc, &kc, &vc).unwrap();
            assert_eq!(rec.frame_rev, rev);
            assert_eq!(rec.zone_a_len, 12);
            assert_eq!(rec.zone_b_len, 10);
            assert_eq!(rec.zone_c_len, c_len);
            assert!(
                rec.total_logical_len <= 12 + 10 + max_zone_c,
                "Zone C length must stay O(1) bounded, got {}",
                rec.total_logical_len
            );
        }

        // 3. Verify Zone A and Zone B are 100% BIT-EXACT identical after 100 Zone C rewrites!
        assert_eq!(mgr.zone_c_rewrites(), 100);
        assert_eq!(mgr.zone_ab_bit_exact_sha256(), ab_digest_before);
        assert_eq!(mgr.zone_a_slices().0, a_t0.as_slice());
        assert_eq!(mgr.zone_a_slices().1, a_k0.as_slice());
        assert_eq!(mgr.zone_a_slices().2, a_v0.as_slice());
        assert_eq!(mgr.zone_b_slices().0, b_t0.as_slice());
        assert_eq!(mgr.zone_b_slices().1, b_k0.as_slice());
        assert_eq!(mgr.zone_b_slices().2, b_v0.as_slice());

        // 4. Stale `frame_rev <= 100` MUST be rejected fail-closed!
        let (ts, ks, vs) = mk_kv(4, stride, 9.0);
        assert!(mgr.overwrite_zone_c_ephemeral(100, &ts, &ks, &vs).is_err());
        assert!(mgr.overwrite_zone_c_ephemeral(50, &ts, &ks, &vs).is_err());
        assert_eq!(mgr.zone_ab_bit_exact_sha256(), ab_digest_before);
    }
}
