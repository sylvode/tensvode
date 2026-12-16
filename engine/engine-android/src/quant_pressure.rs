//! Android 5-tier `onTrimMemory` quantized memory-pressure adapter (`Q33`).
//!
//! Maps [`AndroidTrimLevel`] (`RunningModerate`, `RunningLow`, `RunningCritical`, `UiHidden`,
//! `BackgroundComplete -> Complete`) onto [`MobileMemoryPressureManager`] and generational
//! [`TvQuantHandle`], guaranteeing deterministic zero-lease eviction, strict refusal to
//! evict in-flight leased pages (`SnapshotLeaseConflict`, exit 64), and immutable active
//! session quantization precision.

use tensvode_core_error::CoreResult;
use tensvode_engine_ffi::{
    AndroidTrimTier, MobileMemoryPressureManager, MobilePressureSignal, PressureEvictionReport,
    QuantPageKind, SessionPrecisionSnapshot, TvQuantHandle,
};

use crate::AndroidTrimLevel;

/// Converts [`AndroidTrimLevel`] into the canonical 5-tier [`AndroidTrimTier`].
#[must_use]
pub const fn to_android_trim_tier(level: AndroidTrimLevel) -> AndroidTrimTier {
    match level {
        AndroidTrimLevel::RunningModerate => AndroidTrimTier::RunningModerate,
        AndroidTrimLevel::RunningLow => AndroidTrimTier::RunningLow,
        AndroidTrimLevel::RunningCritical => AndroidTrimTier::RunningCritical,
        AndroidTrimLevel::UiHidden => AndroidTrimTier::UiHidden,
        AndroidTrimLevel::BackgroundComplete => AndroidTrimTier::Complete,
    }
}

/// Android quantized memory-pressure controller bound to a generational [`TvQuantHandle`].
#[derive(Clone, Debug)]
pub struct AndroidQuantPressureAdapter {
    manager: MobileMemoryPressureManager,
    active_handle: TvQuantHandle,
}

impl AndroidQuantPressureAdapter {
    /// Opens a new Android quantized session pinned to `(weight_format_id, kv_format_id)`.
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

    /// Dispatches an Android 5-tier `onTrimMemory` callback deterministically.
    pub fn on_trim_memory(
        &mut self,
        level: AndroidTrimLevel,
    ) -> CoreResult<PressureEvictionReport> {
        let signal = MobilePressureSignal::Android(to_android_trim_tier(level));
        self.manager.handle_pressure(self.active_handle, signal)
    }

    /// Dispatches an Android `onTrimMemory` callback with a mandatory byte target, refusing to
    /// evict in-flight leased pages (`SnapshotLeaseConflict`, exit 64).
    pub fn on_trim_memory_with_target(
        &mut self,
        level: AndroidTrimLevel,
        min_reclaim_bytes: u64,
    ) -> CoreResult<PressureEvictionReport> {
        let signal = MobilePressureSignal::Android(to_android_trim_tier(level));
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
    fn t_q33_pos_android_5_tier_trim_memory_evicts_zero_lease_and_preserves_precision() {
        let mut droid =
            AndroidQuantPressureAdapter::open("tv.sym_int4_v1", "tv.sym_int8_v1").unwrap();
        droid
            .register_page(100, QuantPageKind::PrefetchPool, 4096, "tv.sym_int4_v1")
            .unwrap();
        droid
            .register_page(101, QuantPageKind::ResidentWeight, 8192, "tv.sym_int4_v1")
            .unwrap();
        droid
            .register_page(102, QuantPageKind::ResidentWeight, 8192, "tv.sym_int4_v1")
            .unwrap();
        droid
            .register_page(103, QuantPageKind::KvCache, 4096, "tv.sym_int8_v1")
            .unwrap();
        droid.acquire_lease(102).unwrap();

        // 1. RunningModerate -> evicts zero-lease prefetch pool only.
        let r1 = droid
            .on_trim_memory(AndroidTrimLevel::RunningModerate)
            .unwrap();
        assert_eq!(r1.evicted_prefetch_pages, vec![100]);
        assert!(r1.evicted_zero_lease_pages.is_empty());

        // 2. RunningLow -> evicts half of remaining zero-lease pages (101).
        let r2 = droid.on_trim_memory(AndroidTrimLevel::RunningLow).unwrap();
        assert_eq!(r2.evicted_zero_lease_pages, vec![101]);
        assert_eq!(r2.retained_leased_pages, vec![102]);

        // 3. RunningCritical / UiHidden / Complete -> evicts all remaining zero-lease (103), retains 102.
        let r3 = droid
            .on_trim_memory(AndroidTrimLevel::RunningCritical)
            .unwrap();
        assert_eq!(r3.evicted_zero_lease_pages, vec![103]);
        assert_eq!(r3.retained_leased_pages, vec![102]);
        assert!(r3.precision_preserved);

        let r4 = droid.on_trim_memory(AndroidTrimLevel::UiHidden).unwrap();
        assert_eq!(r4.retained_leased_pages, vec![102]);
        let r5 = droid
            .on_trim_memory(AndroidTrimLevel::BackgroundComplete)
            .unwrap();
        assert_eq!(r5.retained_leased_pages, vec![102]);
        assert_eq!(r5.weight_format_id, "tv.sym_int4_v1");

        droid.release_lease(102).unwrap();
        droid.close().unwrap();
    }

    #[test]
    fn t_q33_neg_android_refuses_leased_eviction_and_precision_mutation() {
        let mut droid =
            AndroidQuantPressureAdapter::open("tv.sym_int4_v1", "tv.sym_int8_v1").unwrap();
        droid
            .register_page(7, QuantPageKind::ResidentWeight, 32_768, "tv.sym_int4_v1")
            .unwrap();
        droid.acquire_lease(7).unwrap();

        let err = droid
            .on_trim_memory_with_target(AndroidTrimLevel::BackgroundComplete, 8192)
            .unwrap_err();
        assert_eq!(
            err.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(err.cli_exit_code(), 64);

        let p_err = droid
            .attempt_alter_precision("tv.sym_int3_v1", "tv.sym_int8_v1")
            .unwrap_err();
        assert_eq!(
            p_err.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(p_err.cli_exit_code(), 64);
    }
}
