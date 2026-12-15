//! Apple Silicon hardware capability probe (`Apple7..Apple10` + `Metal 4`) and deterministic
//! startup unified-memory budget planner anchored to the 1M (`1,048,576`) context baseline.

/// Default context length baseline (`1M` tokens).
pub const APPLE_PLAN_CONTEXT_BASELINE_1M: usize = 1_048_576;

/// Coarse Apple GPU family tier probed directly from `MTLDevice::supportsFamily:`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AppleSiliconGpuTier {
    /// Non-macOS or non-Apple fallback.
    Fallback,
    /// M1 family (`MTLGPUFamilyApple7`).
    Apple7M1,
    /// M2 family (`MTLGPUFamilyApple8`).
    Apple8M2,
    /// M3 / M4 family (`MTLGPUFamilyApple9`: native `bfloat16`, Dynamic Caching).
    Apple9M3M4,
    /// M5+ family (`MTLGPUFamilyApple10`: GPU Neural Accelerators + Metal 4 NAX).
    Apple10M5Plus,
}

impl AppleSiliconGpuTier {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fallback => "fallback",
            Self::Apple7M1 => "apple7-m1",
            Self::Apple8M2 => "apple8-m2",
            Self::Apple9M3M4 => "apple9-m3-m4",
            Self::Apple10M5Plus => "apple10-m5+",
        }
    }
}

/// Hardware capabilities probed from the active Apple Metal GPU device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppleHardwareCapabilities {
    pub device_name: String,
    pub tier: AppleSiliconGpuTier,
    pub recommended_working_set_bytes: u64,
    pub has_unified_memory: bool,
    pub supports_native_bfloat: bool,
    pub supports_dynamic_caching: bool,
    pub supports_metal4: bool,
    pub supports_metal4_nax: bool,
    pub supports_sparse_virtual_kv: bool,
}

impl AppleHardwareCapabilities {
    /// Probes the default system Metal GPU on macOS/iOS (`feature = "metal"`), or returns a
    /// safe deterministic fallback descriptor on non-Metal builds.
    #[must_use]
    pub fn probe_current() -> Self {
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            if let Some(dev) = objc2_metal::MTLCreateSystemDefaultDevice() {
                return Self::from_metal_device(&dev);
            }
        }
        Self {
            device_name: "non-metal-host".to_string(),
            tier: AppleSiliconGpuTier::Fallback,
            recommended_working_set_bytes: 0,
            has_unified_memory: false,
            supports_native_bfloat: false,
            supports_dynamic_caching: false,
            supports_metal4: false,
            supports_metal4_nax: false,
            supports_sparse_virtual_kv: false,
        }
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[allow(unsafe_code)]
    #[must_use]
    pub fn from_metal_device(
        device: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice>,
    ) -> Self {
        use objc2::msg_send;
        use objc2_metal::MTLDevice as _;

        let device_name = device.name().to_string();
        let recommended_working_set_bytes = device.recommendedMaxWorkingSetSize();
        let has_unified_memory = device.hasUnifiedMemory();

        // Standard Apple MTLGPUFamily enum raw values:
        // Apple7=1007, Apple8=1008, Apple9=1009, Apple10=1010, Metal4=5002.
        // SAFETY: `supportsFamily:` is a read-only selector on `MTLDevice`.
        let (a7, a8, a9, a10, m4) = unsafe {
            let a7: bool = msg_send![device, supportsFamily: 1007_isize];
            let a8: bool = msg_send![device, supportsFamily: 1008_isize];
            let a9: bool = msg_send![device, supportsFamily: 1009_isize];
            let a10: bool = msg_send![device, supportsFamily: 1010_isize];
            let m4: bool = msg_send![device, supportsFamily: 5002_isize];
            (a7, a8, a9, a10, m4)
        };

        let tier = if a10 {
            AppleSiliconGpuTier::Apple10M5Plus
        } else if a9 {
            AppleSiliconGpuTier::Apple9M3M4
        } else if a8 {
            AppleSiliconGpuTier::Apple8M2
        } else if a7 {
            AppleSiliconGpuTier::Apple7M1
        } else {
            AppleSiliconGpuTier::Fallback
        };

        let nax_allowed = std::env::var("TV_METAL4_NAX").ok().as_deref() != Some("0");
        let bfloat_allowed = std::env::var("TV_APPLE9_BFLOAT").ok().as_deref() != Some("0");
        let supports_native_bfloat = bfloat_allowed && tier >= AppleSiliconGpuTier::Apple9M3M4;
        let supports_dynamic_caching = tier >= AppleSiliconGpuTier::Apple9M3M4;
        let supports_metal4_nax = nax_allowed && a10 && m4;
        let supports_sparse_virtual_kv = m4 && tier >= AppleSiliconGpuTier::Apple9M3M4;

        Self {
            device_name,
            tier,
            recommended_working_set_bytes,
            has_unified_memory,
            supports_native_bfloat,
            supports_dynamic_caching,
            supports_metal4: m4,
            supports_metal4_nax,
            supports_sparse_virtual_kv,
        }
    }

    /// Deterministic synthetic profile for unit tests across Apple7..Apple10 tiers.
    #[must_use]
    pub fn synthetic(tier: AppleSiliconGpuTier, working_set_gb: u64, metal4: bool) -> Self {
        Self {
            device_name: format!("synthetic-{}", tier.as_str()),
            tier,
            recommended_working_set_bytes: working_set_gb.saturating_mul(1024 * 1024 * 1024),
            has_unified_memory: tier != AppleSiliconGpuTier::Fallback,
            supports_native_bfloat: tier >= AppleSiliconGpuTier::Apple9M3M4,
            supports_dynamic_caching: tier >= AppleSiliconGpuTier::Apple9M3M4,
            supports_metal4: metal4,
            supports_metal4_nax: metal4 && tier >= AppleSiliconGpuTier::Apple10M5Plus,
            supports_sparse_virtual_kv: metal4 && tier >= AppleSiliconGpuTier::Apple9M3M4,
        }
    }
}

/// Inputs required to build a deterministic startup [`AppleUnifiedMemoryPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryPlanRequest {
    pub model_weights_bytes: u64,
    pub draft_model_bytes: u64,
    pub kv_bytes_per_token: u64,
    pub recurrent_state_bytes_per_slot: u64,
    pub scratch_bytes: u64,
    pub target_context_tokens: usize,
    pub requested_slots: usize,
}

/// Startup unified-memory allocation plan matching Metal's working-set limits while preserving
/// the `1M` (`1,048,576`) context baseline via demand-paged sparse virtual KV when needed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppleUnifiedMemoryPlan {
    pub hardware: AppleHardwareCapabilities,
    pub usable_budget_bytes: u64,
    pub reserved_static_bytes: u64,
    pub available_kv_bytes: u64,
    pub full_1m_kv_bytes: u64,
    pub dense_kv_tokens_capacity: usize,
    pub virtual_sparse_context_tokens: usize,
    pub requires_paged_or_quant_kv_for_1m: bool,
    pub recommended_max_concurrent_slots: usize,
    pub fits_in_working_set: bool,
}

impl AppleUnifiedMemoryPlan {
    /// Computes a deterministic unified-memory plan using 92% of `recommendedMaxWorkingSetSize`
    /// to leave OS/compositor headroom and prevent macOS memory-pressure timeouts.
    #[must_use]
    pub fn build(hardware: AppleHardwareCapabilities, req: MemoryPlanRequest) -> Self {
        let usable_budget_bytes = (hardware.recommended_working_set_bytes.saturating_mul(92)) / 100;
        let reserved_static_bytes = req
            .model_weights_bytes
            .saturating_add(req.draft_model_bytes)
            .saturating_add(req.scratch_bytes);
        let fits_in_working_set = usable_budget_bytes > reserved_static_bytes;
        let available_kv_bytes = usable_budget_bytes.saturating_sub(reserved_static_bytes);

        let target_ctx = req
            .target_context_tokens
            .max(APPLE_PLAN_CONTEXT_BASELINE_1M);
        let full_1m_kv_bytes = req.kv_bytes_per_token.saturating_mul(target_ctx as u64);

        let dense_kv_tokens_capacity = available_kv_bytes
            .checked_div(req.kv_bytes_per_token)
            .map_or(target_ctx, |n| n.min(target_ctx as u64) as usize);

        let requires_paged_or_quant_kv_for_1m = full_1m_kv_bytes > available_kv_bytes;

        // Budget concurrent slots assuming 32K active physical tokens per concurrent slot +
        // recurrent state footprint (GDN/SWA).
        let active_per_slot = req
            .kv_bytes_per_token
            .saturating_mul(32_768)
            .saturating_add(req.recurrent_state_bytes_per_slot)
            .max(1);
        let max_by_ram = (available_kv_bytes / active_per_slot).clamp(1, 16) as usize;
        let recommended_max_concurrent_slots = if !fits_in_working_set {
            1
        } else {
            max_by_ram.min(req.requested_slots.max(1))
        };

        Self {
            hardware,
            usable_budget_bytes,
            reserved_static_bytes,
            available_kv_bytes,
            full_1m_kv_bytes,
            dense_kv_tokens_capacity,
            virtual_sparse_context_tokens: target_ctx,
            requires_paged_or_quant_kv_for_1m,
            recommended_max_concurrent_slots,
            fits_in_working_set,
        }
    }

    /// Formats a single-line structured startup telemetry summary.
    #[must_use]
    pub fn telemetry_line(&self) -> String {
        format!(
            "[tv-apple-plan] gpu=\"{}\" tier={} metal4={} nax={} bfloat={} sparse_kv={} usable_gib={:.1} static_gib={:.1} kv_avail_gib={:.1} dense_kv_tok={} virtual_ctx={} max_slots={}",
            self.hardware.device_name,
            self.hardware.tier.as_str(),
            self.hardware.supports_metal4,
            self.hardware.supports_metal4_nax,
            self.hardware.supports_native_bfloat,
            self.hardware.supports_sparse_virtual_kv,
            self.usable_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.reserved_static_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.available_kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.dense_kv_tokens_capacity,
            self.virtual_sparse_context_tokens,
            self.recommended_max_concurrent_slots,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apple_memory_plan_respects_1m_baseline_and_tiers() {
        let m5_max =
            AppleHardwareCapabilities::synthetic(AppleSiliconGpuTier::Apple10M5Plus, 96, true);
        assert!(m5_max.supports_metal4_nax);
        assert!(m5_max.supports_native_bfloat);
        assert!(m5_max.supports_sparse_virtual_kv);

        let plan = AppleUnifiedMemoryPlan::build(
            m5_max,
            MemoryPlanRequest {
                model_weights_bytes: 22 * 1024 * 1024 * 1024,
                draft_model_bytes: 512 * 1024 * 1024,
                kv_bytes_per_token: 40 * 1024, // 40 KiB/tok across full-attn layers
                recurrent_state_bytes_per_slot: 64 * 1024 * 1024,
                scratch_bytes: 512 * 1024 * 1024,
                target_context_tokens: APPLE_PLAN_CONTEXT_BASELINE_1M,
                requested_slots: 8,
            },
        );
        assert!(plan.fits_in_working_set);
        assert_eq!(
            plan.virtual_sparse_context_tokens,
            APPLE_PLAN_CONTEXT_BASELINE_1M
        );
        assert!(plan.dense_kv_tokens_capacity >= 1_048_576);
        assert!(!plan.requires_paged_or_quant_kv_for_1m);
        assert_eq!(plan.recommended_max_concurrent_slots, 8);

        let m2_pro = AppleHardwareCapabilities::synthetic(AppleSiliconGpuTier::Apple8M2, 24, false);
        assert!(!m2_pro.supports_native_bfloat);
        assert!(!m2_pro.supports_metal4_nax);
        assert!(!m2_pro.supports_sparse_virtual_kv);
    }
}
