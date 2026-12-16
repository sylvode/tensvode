//! iOS 4-tier Jetsam quantized memory-pressure adapter (`Q33`).
//!
//! Maps [`IosMemoryPressure`] (`Normal`, `Warning`, `UrgentJetSamApproaching`,
//! `CriticalBackground`) onto [`MobileMemoryPressureManager`] and generational
//! [`TvQuantHandle`], guaranteeing deterministic zero-lease eviction, strict refusal to
//! evict in-flight leased pages (`SnapshotLeaseConflict`, exit 64), and immutable active
//! session quantization precision.

use tensvode_core_error::CoreResult;
use tensvode_engine_ffi::{
    IosJetsamTier, MobileMemoryPressureManager, MobilePressureSignal, PressureEvictionReport,
    QuantPageKind, SessionPrecisionSnapshot, TvQuantHandle,
};

use crate::IosMemoryPressure;

/// Converts [`IosMemoryPressure`] into the canonical 4-tier [`IosJetsamTier`].
#[must_use]
pub const fn to_ios_jetsam_tier(level: IosMemoryPressure) -> IosJetsamTier {
    match level {
        IosMemoryPressure::Normal => IosJetsamTier::Normal,
        IosMemoryPressure::Warning => IosJetsamTier::Warning,
        IosMemoryPressure::UrgentJetSamApproaching => IosJetsamTier::Urgent,
        IosMemoryPressure::CriticalBackground => IosJetsamTier::Critical,
    }
}

/// iOS quantized memory-pressure controller bound to a generational [`TvQuantHandle`].
#[derive(Clone, Debug)]
pub struct IosQuantPressureAdapter {
    manager: MobileMemoryPressureManager,
    active_handle: TvQuantHandle,
}

impl IosQuantPressureAdapter {
    /// Opens a new iOS quantized session pinned to `(weight_format_id, kv_format_id)`.
    pub fn open(
        weight_format_id: impl Into<String>,
        kv_format_id: impl Into<String>,
    ) -> CoreResult<Self> {
        let mut manager = MobileMemoryPressureManager::new();
        let active_handle = manager.open_session(weight_format_id, kv_format_id)?;
        Ok(Self {
            manager,
            active_handle,
        })
    }

    #[must_use]
    pub const fn handle(&self) -> TvQuantHandle {
        self.active_handle
    }

    pub fn register_page(
        &mut self,
        page_id: u64,
        kind: QuantPageKind,
        bytes: u64,
        format_id: impl Into<String>,
    ) -> CoreResult<()> {
        self.manager
            .register_page(self.active_handle, page_id, kind, bytes, format_id)
    }

    pub fn acquire_lease(&mut self, page_id: u64) -> CoreResult<u32> {
        self.manager.acquire_lease(self.active_handle, page_id)
    }

    pub fn release_lease(&mut self, page_id: u64) -> CoreResult<u32> {
        self.manager.release_lease(self.active_handle, page_id)
    }

    /// Dispatches an iOS 4-tier Jetsam notification deterministically.
    pub fn on_jetsam_pressure(
        &mut self,
        level: IosMemoryPressure,
    ) -> CoreResult<PressureEvictionReport> {
        let signal = MobilePressureSignal::Ios(to_ios_jetsam_tier(level));
        self.manager.handle_pressure(self.active_handle, signal)
    }

    /// Dispatches an iOS Jetsam notification with a mandatory reclaim target, rejecting any
    /// eviction that would violate an in-flight page lease (`SnapshotLeaseConflict`, exit 64).
    pub fn on_jetsam_pressure_with_target(
        &mut self,
        level: IosMemoryPressure,
        min_reclaim_bytes: u64,
    ) -> CoreResult<PressureEvictionReport> {
        let signal = MobilePressureSignal::Ios(to_ios_jetsam_tier(level));
        self.manager
            .handle_pressure_with_target(self.active_handle, signal, min_reclaim_bytes)
    }

    /// Rejects mid-session quantization precision mutation (`SnapshotLeaseConflict`, exit 64).
    pub fn attempt_alter_precision(
        &mut self,
        new_weight_format_id: &str,
        new_kv_format_id: &str,
    ) -> CoreResult<()> {
        self.manager.attempt_alter_session_precision(
            self.active_handle,
            new_weight_format_id,
            new_kv_format_id,
        )
    }

    pub fn snapshot(&self) -> CoreResult<SessionPrecisionSnapshot> {
        self.manager.session_snapshot(self.active_handle)
    }

    pub fn close(&mut self) -> CoreResult<()> {
        self.manager.close_session(self.active_handle)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_error::QuantErrorCode;

    #[test]
    fn t_q33_pos_ios_4_tier_jetsam_evicts_zero_lease_and_preserves_precision() {
        let mut ios = IosQuantPressureAdapter::open("tv.sym_int4_v1", "tv.sym_int8_v1").unwrap();
        ios.register_page(1, QuantPageKind::PrefetchPool, 4096, "tv.sym_int4_v1")
            .unwrap();
        ios.register_page(2, QuantPageKind::ResidentWeight, 8192, "tv.sym_int4_v1")
            .unwrap();
        ios.register_page(3, QuantPageKind::ResidentWeight, 8192, "tv.sym_int4_v1")
            .unwrap();
        ios.register_page(4, QuantPageKind::KvCache, 4096, "tv.sym_int8_v1")
            .unwrap();
        ios.acquire_lease(3).unwrap();

        let n = ios.on_jetsam_pressure(IosMemoryPressure::Normal).unwrap();
        assert_eq!(n.reclaimed_bytes, 0);

        let w = ios.on_jetsam_pressure(IosMemoryPressure::Warning).unwrap();
        assert_eq!(w.evicted_prefetch_pages, vec![1]);
        assert!(w.precision_preserved);

        let u = ios
            .on_jetsam_pressure(IosMemoryPressure::UrgentJetSamApproaching)
            .unwrap();
        assert_eq!(u.evicted_zero_lease_pages, vec![2]);
        assert_eq!(u.retained_leased_pages, vec![3]);

        let c = ios
            .on_jetsam_pressure(IosMemoryPressure::CriticalBackground)
            .unwrap();
        assert_eq!(c.evicted_zero_lease_pages, vec![4]);
        assert_eq!(c.retained_leased_pages, vec![3]);
        assert_eq!(c.weight_format_id, "tv.sym_int4_v1");

        ios.release_lease(3).unwrap();
        ios.close().unwrap();
    }

    #[test]
    fn t_q33_neg_ios_refuses_leased_eviction_and_precision_downgrade() {
        let mut ios = IosQuantPressureAdapter::open("tv.sym_int4_v1", "tv.sym_int8_v1").unwrap();
        ios.register_page(9, QuantPageKind::ResidentWeight, 16_384, "tv.sym_int4_v1")
            .unwrap();
        ios.acquire_lease(9).unwrap();

        let err = ios
            .on_jetsam_pressure_with_target(IosMemoryPressure::CriticalBackground, 4096)
            .unwrap_err();
        assert_eq!(
            err.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(err.cli_exit_code(), 64);

        let p_err = ios
            .attempt_alter_precision("tv.sym_int2_v1", "tv.sym_int8_v1")
            .unwrap_err();
        assert_eq!(
            p_err.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(p_err.cli_exit_code(), 64);
    }
}
