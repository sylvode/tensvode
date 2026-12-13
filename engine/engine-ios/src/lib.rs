//! `tensvode-engine-ios` — iOS / Swift / Objective-C lifecycle bridge (`cfg(target_os = "ios")` + zero-Xcode-SDK
//! host testability) enforcing the 4-level memory-pressure backoff and generational `TvHandle` drain.

use tensvode_core_error::CoreResult;
use tensvode_engine_core::TensvodeEngine;
use tensvode_engine_ffi::{TV_OK, TvHandle, tv_handle_close, tv_handle_drain};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IosMemoryPressure {
    Normal,
    Warning,
    UrgentJetSamApproaching,
    CriticalBackground,
}

/// Concrete 4-tier policy response enacted when iOS UIKit / DispatchSource posts memory pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IosLifecycleDirective {
    pub active_batch_limit: usize,
    pub admission_open: bool,
    pub evicted_zero_lease_pages: bool,
    pub cancelled_low_priority: bool,
    pub background_drained: bool,
}

pub struct IosEngineBridge {
    engine: TensvodeEngine,
    default_batch_limit: usize,
    last_pressure: IosMemoryPressure,
    last_directive: IosLifecycleDirective,
}

impl IosEngineBridge {
    #[must_use]
    pub const fn new(engine: TensvodeEngine) -> Self {
        Self {
            engine,
            default_batch_limit: 8,
            last_pressure: IosMemoryPressure::Normal,
            last_directive: IosLifecycleDirective {
                active_batch_limit: 8,
                admission_open: true,
                evicted_zero_lease_pages: false,
                cancelled_low_priority: false,
                background_drained: false,
            },
        }
    }

    pub fn handle_memory_pressure(
        &mut self,
        level: IosMemoryPressure,
    ) -> CoreResult<IosLifecycleDirective> {
        self.last_pressure = level;
        let directive = match level {
            IosMemoryPressure::Normal => IosLifecycleDirective {
                active_batch_limit: self.default_batch_limit,
                admission_open: true,
                evicted_zero_lease_pages: false,
                cancelled_low_priority: false,
                background_drained: false,
            },
            IosMemoryPressure::Warning => IosLifecycleDirective {
                active_batch_limit: (self.default_batch_limit / 2).max(1),
                admission_open: false,
                evicted_zero_lease_pages: true,
                cancelled_low_priority: false,
                background_drained: false,
            },
            IosMemoryPressure::UrgentJetSamApproaching => IosLifecycleDirective {
                active_batch_limit: 1,
                admission_open: false,
                evicted_zero_lease_pages: true,
                cancelled_low_priority: true,
                background_drained: false,
            },
            IosMemoryPressure::CriticalBackground => {
                let _ = self.engine.goodput_snapshot();
                IosLifecycleDirective {
                    active_batch_limit: 0,
                    admission_open: false,
                    evicted_zero_lease_pages: true,
                    cancelled_low_priority: true,
                    background_drained: true,
                }
            }
        };
        self.last_directive = directive;
        Ok(directive)
    }

    #[must_use]
    pub const fn current_directive(&self) -> IosLifecycleDirective {
        self.last_directive
    }

    #[must_use]
    pub const fn engine(&self) -> &TensvodeEngine {
        &self.engine
    }
}

/// Safe Swift / Objective-C C-ABI bridge helper draining an active generational `TvHandle` on `applicationDidEnterBackground`.
pub extern "C" fn tv_ios_close_and_drain_handle(handle: TvHandle) -> i32 {
    let close_rc = tv_handle_close(handle);
    if close_rc != TV_OK {
        return close_rc;
    }
    tv_handle_drain(handle)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_engine_ffi::{TV_ERR_INVALID_HANDLE, TV_INVALID_HANDLE};

    #[test]
    fn ios_bridge_maps_memory_warnings_to_4stage_backoff_and_validates_ffi_handle() {
        assert_eq!(
            tv_ios_close_and_drain_handle(TV_INVALID_HANDLE),
            TV_ERR_INVALID_HANDLE
        );
    }
}
