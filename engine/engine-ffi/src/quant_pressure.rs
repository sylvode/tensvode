//! Generational `TvQuantHandle` and `MobileMemoryPressureManager` (`Q33`).
//!
//! Maps iOS 4-tier Jetsam (`Normal`, `Warning`, `Urgent`, `Critical`) and Android 5-tier
//! `onTrimMemory` (`RunningModerate`, `RunningLow`, `RunningCritical`, `UiHidden`, `Complete`)
//! to deterministic eviction of zero-lease pages & prefetch pools while strictly refusing to
//! evict in-flight leased pages or alter active session quantization precision
//! (`QuantErrorCode::SnapshotLeaseConflict`, exit 64).

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

/// 64-bit generational handle `(slot: u32, generation: NonZeroU32)` identifying an active
/// quantized mobile session with zero stale-handle aliasing (`Q33`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TvQuantHandle {
    slot: u32,
    generation: NonZeroU32,
}

impl TvQuantHandle {
    /// Constructs a handle from `(slot, generation)`.
    #[must_use]
    pub const fn new(slot: u32, generation: NonZeroU32) -> Self {
        Self { slot, generation }
    }

    /// Packs `(generation << 32) | slot` into a stable 64-bit FFI handle value.
    #[must_use]
    pub const fn to_raw(self) -> u64 {
        ((self.generation.get() as u64) << 32) | (self.slot as u64)
    }

    /// Unpacks a raw 64-bit handle, rejecting zero generation (`TV_INVALID_HANDLE`).
    #[must_use]
    pub const fn from_raw(raw: u64) -> Option<Self> {
        let gen_u32 = (raw >> 32) as u32;
        let slot = (raw & 0xFFFF_FFFF) as u32;
        match NonZeroU32::new(gen_u32) {
            Some(generation) => Some(Self { slot, generation }),
            None => None,
        }
    }

    #[must_use]
    pub const fn slot(self) -> u32 {
        self.slot
    }

    #[must_use]
    pub const fn generation(self) -> NonZeroU32 {
        self.generation
    }
}

/// iOS 4-tier Jetsam memory pressure taxonomy (`Q33`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IosJetsamTier {
    Normal,
    Warning,
    Urgent,
    Critical,
}

/// Android 5-tier `ComponentCallbacks2.onTrimMemory` taxonomy (`Q33`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AndroidTrimTier {
    RunningModerate,
    RunningLow,
    RunningCritical,
    UiHidden,
    Complete,
}

impl AndroidTrimTier {
    /// Maps standard Android `TRIM_MEMORY_*` integer levels to the 5-tier taxonomy.
    #[must_use]
    pub const fn from_android_code(code: i32) -> Self {
        match code {
            0..=7 => Self::RunningModerate,
            8..=12 => Self::RunningLow,
            13..=17 => Self::RunningCritical,
            18..=39 => Self::UiHidden,
            _ => Self::Complete,
        }
    }
}

/// Unified mobile OS memory-pressure signal handled by [`MobileMemoryPressureManager`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MobilePressureSignal {
    Ios(IosJetsamTier),
    Android(AndroidTrimTier),
}

/// Memory pool category for a quantized session page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QuantPageKind {
    /// Speculative expert/shard prefetch buffer (reclaimed first under pressure).
    PrefetchPool,
    /// Quantized resident weight page (evicted only when `active_leases == 0`).
    ResidentWeight,
    /// Quantized KV-cache page (evicted only when `active_leases == 0`).
    KvCache,
}

/// Resident or prefetched quantized page tracked inside a session slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantPageEntry {
    pub page_id: u64,
    pub kind: QuantPageKind,
    pub bytes: u64,
    pub format_id: String,
    pub active_leases: u32,
    pub last_access_tick: u64,
}

/// Immutable active-session quantization precision contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionPrecisionSnapshot {
    pub handle: TvQuantHandle,
    pub weight_format_id: String,
    pub kv_format_id: String,
    pub total_pages: usize,
    pub leased_pages: usize,
    pub resident_bytes: u64,
}

/// Deterministic eviction & admission outcome returned by pressure handling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PressureEvictionReport {
    pub handle: TvQuantHandle,
    pub signal: MobilePressureSignal,
    pub evicted_prefetch_pages: Vec<u64>,
    pub evicted_zero_lease_pages: Vec<u64>,
    pub retained_leased_pages: Vec<u64>,
    pub reclaimed_bytes: u64,
    pub remaining_bytes: u64,
    pub admission_paused: bool,
    pub precision_preserved: bool,
    pub weight_format_id: String,
    pub kv_format_id: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EvictionPolicy {
    None,
    PrefetchOnly,
    PrefetchAndHalfZeroLease,
    AllZeroLease,
}

#[derive(Clone, Debug)]
struct QuantSessionSlot {
    generation: NonZeroU32,
    active: bool,
    weight_format_id: String,
    kv_format_id: String,
    admission_paused: bool,
    access_clock: u64,
    pages: BTreeMap<u64, QuantPageEntry>,
}

/// Generational mobile quantized session & deterministic memory-pressure manager (`Q33`).
#[derive(Clone, Debug, Default)]
pub struct MobileMemoryPressureManager {
    slots: Vec<QuantSessionSlot>,
}

impl MobileMemoryPressureManager {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Opens a new quantized session pinned to `(weight_format_id, kv_format_id)` and returns a
    /// fresh generational [`TvQuantHandle`].
    pub fn open_session(
        &mut self,
        weight_format_id: impl Into<String>,
        kv_format_id: impl Into<String>,
    ) -> CoreResult<TvQuantHandle> {
        let weight_format_id = weight_format_id.into();
        let kv_format_id = kv_format_id.into();
        if weight_format_id.trim().is_empty() || kv_format_id.trim().is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "MobileMemoryPressureManager::open_session",
                "weight_format_id and kv_format_id must be non-empty",
            ));
        }

        // Reuse the lowest vacant slot while strictly advancing its generation.
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if !slot.active {
                let next_gen = slot.generation.checked_add(1).unwrap_or(NonZeroU32::MIN);
                slot.generation = next_gen;
                slot.active = true;
                slot.weight_format_id = weight_format_id;
                slot.kv_format_id = kv_format_id;
                slot.admission_paused = false;
                slot.access_clock = 0;
                slot.pages.clear();
                return Ok(TvQuantHandle::new(idx as u32, next_gen));
            }
        }

        let slot_idx = u32::try_from(self.slots.len()).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "MobileMemoryPressureManager::open_session",
                "handle slot capacity exceeded u32::MAX",
            )
        })?;
        let generation = NonZeroU32::MIN;
        self.slots.push(QuantSessionSlot {
            generation,
            active: true,
            weight_format_id,
            kv_format_id,
            admission_paused: false,
            access_clock: 0,
            pages: BTreeMap::new(),
        });
        Ok(TvQuantHandle::new(slot_idx, generation))
    }

    /// Registers a quantized page inside an active session.
    ///
    /// Page `format_id` MUST match the session's pinned weight/KV precision contract; silent
    /// precision drift is rejected with [`QuantErrorCode::SnapshotLeaseConflict`] (exit 64).
    pub fn register_page(
        &mut self,
        handle: TvQuantHandle,
        page_id: u64,
        kind: QuantPageKind,
        bytes: u64,
        format_id: impl Into<String>,
    ) -> CoreResult<()> {
        let format_id = format_id.into();
        let slot = self.slot_mut(handle, "register_page")?;
        let expected_fmt = match kind {
            QuantPageKind::KvCache => &slot.kv_format_id,
            QuantPageKind::PrefetchPool | QuantPageKind::ResidentWeight => &slot.weight_format_id,
        };
        if &format_id != expected_fmt {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MobileMemoryPressureManager::register_page",
                format!(
                    "refused mismatched page format `{format_id}` against active session pinned format `{expected_fmt}`"
                ),
            ));
        }
        if slot.pages.contains_key(&page_id) {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MobileMemoryPressureManager::register_page",
                format!("page_id {page_id} already registered in session"),
            ));
        }
        slot.access_clock = slot.access_clock.saturating_add(1);
        let tick = slot.access_clock;
        slot.pages.insert(
            page_id,
            QuantPageEntry {
                page_id,
                kind,
                bytes,
                format_id,
                active_leases: 0,
                last_access_tick: tick,
            },
        );
        Ok(())
    }

    /// Acquires an in-flight execution lease on `page_id`, pinning it against memory-pressure eviction.
    pub fn acquire_lease(&mut self, handle: TvQuantHandle, page_id: u64) -> CoreResult<u32> {
        let slot = self.slot_mut(handle, "acquire_lease")?;
        slot.access_clock = slot.access_clock.saturating_add(1);
        let tick = slot.access_clock;
        let entry = slot.pages.get_mut(&page_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MobileMemoryPressureManager::acquire_lease",
                format!("unknown page_id {page_id}"),
            )
        })?;
        entry.active_leases = entry.active_leases.checked_add(1).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MobileMemoryPressureManager::acquire_lease",
                format!("lease count overflow on page_id {page_id}"),
            )
        })?;
        entry.last_access_tick = tick;
        Ok(entry.active_leases)
    }

    /// Releases an in-flight execution lease on `page_id`.
    pub fn release_lease(&mut self, handle: TvQuantHandle, page_id: u64) -> CoreResult<u32> {
        let slot = self.slot_mut(handle, "release_lease")?;
        let entry = slot.pages.get_mut(&page_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MobileMemoryPressureManager::release_lease",
                format!("unknown page_id {page_id}"),
            )
        })?;
        if entry.active_leases == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MobileMemoryPressureManager::release_lease",
                format!("cannot release lease on page_id {page_id} with zero active leases"),
            ));
        }
        entry.active_leases -= 1;
        Ok(entry.active_leases)
    }

    /// Attempts to explicitly evict a single page; strictly rejects any in-flight leased page
    /// with [`QuantErrorCode::SnapshotLeaseConflict`] (exit 64).
    pub fn evict_page(&mut self, handle: TvQuantHandle, page_id: u64) -> CoreResult<u64> {
        let slot = self.slot_mut(handle, "evict_page")?;
        let entry = slot.pages.get(&page_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MobileMemoryPressureManager::evict_page",
                format!("unknown page_id {page_id}"),
            )
        })?;
        if entry.active_leases > 0 {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MobileMemoryPressureManager::evict_page",
                format!(
                    "refused to evict in-flight page_id {page_id} with {} active lease(s)",
                    entry.active_leases
                ),
            ));
        }
        let bytes = entry.bytes;
        slot.pages.remove(&page_id);
        Ok(bytes)
    }

    /// Strictly refuses any attempt to silently alter active session quantization precision
    /// mid-session (`QuantErrorCode::SnapshotLeaseConflict`, exit 64).
    pub fn attempt_alter_session_precision(
        &mut self,
        handle: TvQuantHandle,
        new_weight_format_id: &str,
        new_kv_format_id: &str,
    ) -> CoreResult<()> {
        let slot = self.slot_ref(handle, "attempt_alter_session_precision")?;
        if new_weight_format_id == slot.weight_format_id && new_kv_format_id == slot.kv_format_id {
            return Ok(());
        }
        Err(CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "MobileMemoryPressureManager::attempt_alter_session_precision",
            format!(
                "refused mid-session quantization precision mutation (`{}`/`{}` -> `{new_weight_format_id}`/`{new_kv_format_id}`); close and reopen session explicitly",
                slot.weight_format_id, slot.kv_format_id
            ),
        ))
    }

    /// Returns an immutable precision and residency snapshot for an active generational handle.
    pub fn session_snapshot(&self, handle: TvQuantHandle) -> CoreResult<SessionPrecisionSnapshot> {
        let slot = self.slot_ref(handle, "session_snapshot")?;
        let leased_pages = slot.pages.values().filter(|p| p.active_leases > 0).count();
        let resident_bytes: u64 = slot.pages.values().map(|p| p.bytes).sum();
        Ok(SessionPrecisionSnapshot {
            handle,
            weight_format_id: slot.weight_format_id.clone(),
            kv_format_id: slot.kv_format_id.clone(),
            total_pages: slot.pages.len(),
            leased_pages,
            resident_bytes,
        })
    }

    /// Applies an iOS 4-tier Jetsam or Android 5-tier `onTrimMemory` signal deterministically.
    ///
    /// Always preserves active session quantization precision and strictly retains all pages
    /// with `active_leases > 0`.
    pub fn handle_pressure(
        &mut self,
        handle: TvQuantHandle,
        signal: MobilePressureSignal,
    ) -> CoreResult<PressureEvictionReport> {
        let (policy, pause_admission) = classify_pressure_policy(signal);
        let slot = self.slot_mut(handle, "handle_pressure")?;
        slot.admission_paused = pause_admission;

        let mut evicted_prefetch_pages = Vec::new();
        let mut evicted_zero_lease_pages = Vec::new();
        let mut reclaimed_bytes = 0_u64;

        if policy != EvictionPolicy::None {
            // Stage 1: deterministically evict all zero-lease prefetch pool pages in LRU order.
            let mut prefetch_candidates: Vec<(u64, u64)> = slot
                .pages
                .values()
                .filter(|p| p.kind == QuantPageKind::PrefetchPool && p.active_leases == 0)
                .map(|p| (p.last_access_tick, p.page_id))
                .collect();
            prefetch_candidates.sort_unstable();
            for (_, pid) in prefetch_candidates {
                if let Some(removed) = slot.pages.remove(&pid) {
                    reclaimed_bytes = reclaimed_bytes.saturating_add(removed.bytes);
                    evicted_prefetch_pages.push(pid);
                }
            }

            // Stage 2: evict zero-lease resident/KV pages according to tier severity.
            if matches!(
                policy,
                EvictionPolicy::PrefetchAndHalfZeroLease | EvictionPolicy::AllZeroLease
            ) {
                let mut zero_lease_candidates: Vec<(u64, u64)> = slot
                    .pages
                    .values()
                    .filter(|p| p.kind != QuantPageKind::PrefetchPool && p.active_leases == 0)
                    .map(|p| (p.last_access_tick, p.page_id))
                    .collect();
                zero_lease_candidates.sort_unstable();

                let evict_count = match policy {
                    EvictionPolicy::PrefetchAndHalfZeroLease => {
                        zero_lease_candidates.len().div_ceil(2)
                    }
                    EvictionPolicy::AllZeroLease => zero_lease_candidates.len(),
                    EvictionPolicy::None | EvictionPolicy::PrefetchOnly => 0,
                };
                for (_, pid) in zero_lease_candidates.into_iter().take(evict_count) {
                    if let Some(removed) = slot.pages.remove(&pid) {
                        reclaimed_bytes = reclaimed_bytes.saturating_add(removed.bytes);
                        evicted_zero_lease_pages.push(pid);
                    }
                }
            }
        }

        let mut retained_leased_pages: Vec<u64> = slot
            .pages
            .values()
            .filter(|p| p.active_leases > 0)
            .map(|p| p.page_id)
            .collect();
        retained_leased_pages.sort_unstable();
        let remaining_bytes: u64 = slot.pages.values().map(|p| p.bytes).sum();

        Ok(PressureEvictionReport {
            handle,
            signal,
            evicted_prefetch_pages,
            evicted_zero_lease_pages,
            retained_leased_pages,
            reclaimed_bytes,
            remaining_bytes,
            admission_paused: slot.admission_paused,
            precision_preserved: true,
            weight_format_id: slot.weight_format_id.clone(),
            kv_format_id: slot.kv_format_id.clone(),
        })
    }

    /// Handles a pressure signal with a mandatory byte reclamation target; if satisfying the
    /// target would require evicting an in-flight leased page, refuses with
    /// [`QuantErrorCode::SnapshotLeaseConflict`] (exit 64) rather than violating lease safety.
    pub fn handle_pressure_with_target(
        &mut self,
        handle: TvQuantHandle,
        signal: MobilePressureSignal,
        min_reclaim_bytes: u64,
    ) -> CoreResult<PressureEvictionReport> {
        let report = self.handle_pressure(handle, signal)?;
        if report.reclaimed_bytes < min_reclaim_bytes && !report.retained_leased_pages.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MobileMemoryPressureManager::handle_pressure_with_target",
                format!(
                    "reclaimed {} bytes < target {min_reclaim_bytes} bytes, but {} in-flight leased page(s) cannot be evicted",
                    report.reclaimed_bytes,
                    report.retained_leased_pages.len()
                ),
            ));
        }
        Ok(report)
    }

    /// Closes an active session once all in-flight page leases have drained, advancing the
    /// slot generation on reuse so the closed [`TvQuantHandle`] can never alias a future session.
    pub fn close_session(&mut self, handle: TvQuantHandle) -> CoreResult<()> {
        let slot = self.slot_mut(handle, "close_session")?;
        let active_leased = slot.pages.values().filter(|p| p.active_leases > 0).count();
        if active_leased > 0 {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "MobileMemoryPressureManager::close_session",
                format!("cannot close session while {active_leased} page(s) hold active leases"),
            ));
        }
        slot.active = false;
        slot.pages.clear();
        Ok(())
    }

    fn slot_ref(&self, handle: TvQuantHandle, op: &'static str) -> CoreResult<&QuantSessionSlot> {
        let idx = handle.slot() as usize;
        let slot = self.slots.get(idx).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                op,
                format!("invalid TvQuantHandle slot {}", handle.slot()),
            )
        })?;
        if !slot.active || slot.generation != handle.generation() {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                op,
                format!(
                    "stale or closed TvQuantHandle (slot={}, gen={}, current_gen={}, active={})",
                    handle.slot(),
                    handle.generation(),
                    slot.generation,
                    slot.active
                ),
            ));
        }
        Ok(slot)
    }

    fn slot_mut(
        &mut self,
        handle: TvQuantHandle,
        op: &'static str,
    ) -> CoreResult<&mut QuantSessionSlot> {
        let idx = handle.slot() as usize;
        let slot = self.slots.get_mut(idx).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                op,
                format!("invalid TvQuantHandle slot {}", handle.slot()),
            )
        })?;
        if !slot.active || slot.generation != handle.generation() {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                op,
                format!(
                    "stale or closed TvQuantHandle (slot={}, gen={}, current_gen={}, active={})",
                    handle.slot(),
                    handle.generation(),
                    slot.generation,
                    slot.active
                ),
            ));
        }
        Ok(slot)
    }
}

const fn classify_pressure_policy(signal: MobilePressureSignal) -> (EvictionPolicy, bool) {
    match signal {
        MobilePressureSignal::Ios(IosJetsamTier::Normal) => (EvictionPolicy::None, false),
        MobilePressureSignal::Ios(IosJetsamTier::Warning)
        | MobilePressureSignal::Android(AndroidTrimTier::RunningModerate) => {
            (EvictionPolicy::PrefetchOnly, false)
        }
        MobilePressureSignal::Ios(IosJetsamTier::Urgent)
        | MobilePressureSignal::Android(AndroidTrimTier::RunningLow) => {
            (EvictionPolicy::PrefetchAndHalfZeroLease, true)
        }
        MobilePressureSignal::Ios(IosJetsamTier::Critical)
        | MobilePressureSignal::Android(
            AndroidTrimTier::RunningCritical
            | AndroidTrimTier::UiHidden
            | AndroidTrimTier::Complete,
        ) => (EvictionPolicy::AllZeroLease, true),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn t_q33_pos_generational_handle_and_deterministic_ios_android_eviction() {
        let mut mgr = MobileMemoryPressureManager::new();
        let h1 = mgr
            .open_session("tv.sym_int4_v1", "tv.sym_int8_v1")
            .unwrap();
        assert_eq!(TvQuantHandle::from_raw(h1.to_raw()), Some(h1));

        // Register prefetch, resident, and KV pages.
        mgr.register_page(h1, 10, QuantPageKind::PrefetchPool, 4096, "tv.sym_int4_v1")
            .unwrap();
        mgr.register_page(
            h1,
            20,
            QuantPageKind::ResidentWeight,
            8192,
            "tv.sym_int4_v1",
        )
        .unwrap();
        mgr.register_page(
            h1,
            30,
            QuantPageKind::ResidentWeight,
            8192,
            "tv.sym_int4_v1",
        )
        .unwrap();
        mgr.register_page(h1, 40, QuantPageKind::KvCache, 4096, "tv.sym_int8_v1")
            .unwrap();
        // Pin page 30 with an active execution lease.
        assert_eq!(mgr.acquire_lease(h1, 30).unwrap(), 1);

        // iOS Normal: zero eviction.
        let r_norm = mgr
            .handle_pressure(h1, MobilePressureSignal::Ios(IosJetsamTier::Normal))
            .unwrap();
        assert_eq!(r_norm.reclaimed_bytes, 0);
        assert!(!r_norm.admission_paused);

        // iOS Warning / Android RunningModerate: evicts zero-lease prefetch pool only.
        let r_warn = mgr
            .handle_pressure(h1, MobilePressureSignal::Ios(IosJetsamTier::Warning))
            .unwrap();
        assert_eq!(r_warn.evicted_prefetch_pages, vec![10]);
        assert!(r_warn.evicted_zero_lease_pages.is_empty());
        assert_eq!(r_warn.retained_leased_pages, vec![30]);
        assert!(r_warn.precision_preserved);
        assert_eq!(r_warn.weight_format_id, "tv.sym_int4_v1");

        // Android RunningLow: evicts half of remaining zero-lease pages in deterministic LRU order (page 20).
        let r_low = mgr
            .handle_pressure(
                h1,
                MobilePressureSignal::Android(AndroidTrimTier::RunningLow),
            )
            .unwrap();
        assert_eq!(r_low.evicted_zero_lease_pages, vec![20]);
        assert_eq!(r_low.retained_leased_pages, vec![30]);
        assert!(r_low.admission_paused);

        // iOS Critical: evicts all remaining zero-lease pages (page 40), strictly retains leased page 30.
        let r_crit = mgr
            .handle_pressure(h1, MobilePressureSignal::Ios(IosJetsamTier::Critical))
            .unwrap();
        assert_eq!(r_crit.evicted_zero_lease_pages, vec![40]);
        assert_eq!(r_crit.retained_leased_pages, vec![30]);
        assert_eq!(r_crit.remaining_bytes, 8192);

        // Release lease, close session, reopen -> generation advances and old handle cannot alias.
        assert_eq!(mgr.release_lease(h1, 30).unwrap(), 0);
        mgr.close_session(h1).unwrap();
        let h2 = mgr
            .open_session("tv.sym_int4_v1", "tv.sym_int8_v1")
            .unwrap();
        assert_eq!(h2.slot(), h1.slot());
        assert_ne!(h2.generation(), h1.generation());
    }

    #[test]
    fn t_q33_neg_refuses_leased_eviction_precision_mutation_and_stale_handle() {
        let mut mgr = MobileMemoryPressureManager::new();
        let h1 = mgr
            .open_session("tv.sym_int4_v1", "tv.sym_int8_v1")
            .unwrap();
        mgr.register_page(
            h1,
            1,
            QuantPageKind::ResidentWeight,
            16_384,
            "tv.sym_int4_v1",
        )
        .unwrap();
        mgr.acquire_lease(h1, 1).unwrap();

        // 1. Direct eviction of leased page -> SnapshotLeaseConflict (exit 64).
        let ev_err = mgr.evict_page(h1, 1).unwrap_err();
        assert_eq!(
            ev_err.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(ev_err.cli_exit_code(), 64);

        // 2. Pressure target forcing leased page eviction -> SnapshotLeaseConflict (exit 64).
        let tgt_err = mgr
            .handle_pressure_with_target(
                h1,
                MobilePressureSignal::Android(AndroidTrimTier::Complete),
                16_384,
            )
            .unwrap_err();
        assert_eq!(
            tgt_err.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(tgt_err.cli_exit_code(), 64);

        // 3. Silent precision mutation mid-session -> SnapshotLeaseConflict (exit 64).
        let mut_err = mgr
            .attempt_alter_session_precision(h1, "tv.sym_int2_v1", "tv.sym_int8_v1")
            .unwrap_err();
        assert_eq!(
            mut_err.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(mut_err.cli_exit_code(), 64);

        // 4. Closing while lease active -> SnapshotLeaseConflict (exit 64).
        let close_err = mgr.close_session(h1).unwrap_err();
        assert_eq!(
            close_err.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );

        // 5. After draining and reopening, stale handle h1 is rejected -> SnapshotLeaseConflict (exit 64).
        mgr.release_lease(h1, 1).unwrap();
        mgr.close_session(h1).unwrap();
        let _h2 = mgr
            .open_session("tv.sym_int4_v1", "tv.sym_int8_v1")
            .unwrap();
        let stale_err = mgr.session_snapshot(h1).unwrap_err();
        assert_eq!(
            stale_err.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(stale_err.cli_exit_code(), 64);
    }
}
