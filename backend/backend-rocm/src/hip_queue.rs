//! Device-ordinal-scoped RAII wrappers for HIP execution streams (`HipStream`) and completion /
//! timing events (`HipEvent`) with fallible `close` and leak-isolating `Drop` semantics.

use std::sync::Arc;
use tensvode_core_error::{CoreError, CoreResult};

use crate::hip_ffi::{DynamicHipDriver, HIP_EVENT_DEFAULT, HIP_EVENT_DISABLE_TIMING};

/// Combines a primary operation result with reverse-order resource cleanup errors so neither the
/// primary fault nor a secondary `hipFree`/`hipStreamDestroy` fault is silently discarded.
pub fn combine_primary_and_cleanup<T>(
    primary: CoreResult<T>,
    cleanup_errors: Vec<CoreError>,
) -> CoreResult<T> {
    match (primary, cleanup_errors.is_empty()) {
        (Ok(val), true) => Ok(val),
        (Ok(_), false) => {
            let joined = cleanup_errors
                .into_iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("; ");
            Err(CoreError::IoError(format!(
                "HIP operation succeeded but resource cleanup failed: {joined}"
            )))
        }
        (Err(err), true) => Err(err),
        (Err(CoreError::Quant(diag)), false) => {
            let joined = cleanup_errors
                .into_iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("; ");
            Err(CoreError::quant(
                diag.code,
                diag.context,
                format!("{} (also cleanup error: {joined})", diag.detail),
            ))
        }
        (Err(err), false) => {
            let joined = cleanup_errors
                .into_iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("; ");
            Err(CoreError::IoError(format!(
                "{err} (also cleanup error: {joined})"
            )))
        }
    }
}

/// Ordinal-scoped RAII HIP stream handle (`hipStream_t`).
#[cfg(unix)]
#[derive(Debug)]
pub struct HipStream {
    driver: Arc<DynamicHipDriver>,
    ordinal: u16,
    raw_stream: usize,
    closed: bool,
}

#[cfg(unix)]
impl HipStream {
    /// Creates a dedicated HIP stream bound to `ordinal`.
    pub fn new(driver: Arc<DynamicHipDriver>, ordinal: u16) -> CoreResult<Self> {
        driver.validate_ordinal(ordinal)?;
        let raw_stream = driver.stream_create_scoped(ordinal)?;
        Ok(Self {
            driver,
            ordinal,
            raw_stream,
            closed: false,
        })
    }

    #[must_use]
    pub const fn ordinal(&self) -> u16 {
        self.ordinal
    }

    #[must_use]
    pub const fn raw_handle(&self) -> usize {
        self.raw_stream
    }

    #[must_use]
    pub fn driver(&self) -> &Arc<DynamicHipDriver> {
        &self.driver
    }

    /// Blocks until all work previously enqueued on this stream completes.
    pub fn synchronize(&self) -> CoreResult<()> {
        self.driver
            .stream_synchronize_scoped(self.ordinal, self.raw_stream)
    }

    /// Synchronizes and destroys the HIP stream, isolating the handle if `hipStreamDestroy` fails.
    pub fn close(mut self) -> CoreResult<()> {
        self.closed = true;
        let handle = self.raw_stream;
        self.raw_stream = 0;
        let sync_res = self.driver.stream_synchronize_scoped(self.ordinal, handle);
        let destroy_res = self.driver.stream_destroy_scoped(self.ordinal, handle);
        match (sync_res, destroy_res) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(e), Ok(())) | (Ok(()), Err(e)) => Err(e),
            (Err(e1), Err(e2)) => combine_primary_and_cleanup(Err(e1), vec![e2]),
        }
    }
}

#[cfg(unix)]
impl Drop for HipStream {
    fn drop(&mut self) {
        if !self.closed && self.raw_stream != 0 {
            let handle = self.raw_stream;
            self.raw_stream = 0;
            self.closed = true;
            let _ = self.driver.stream_synchronize_scoped(self.ordinal, handle);
            let _ = self.driver.stream_destroy_scoped(self.ordinal, handle);
        }
    }
}

/// Ordinal-scoped RAII HIP event handle (`hipEvent_t`) supporting stream recording, host
/// synchronization, and hardware elapsed-time measurement.
#[cfg(unix)]
#[derive(Debug)]
pub struct HipEvent {
    driver: Arc<DynamicHipDriver>,
    ordinal: u16,
    raw_event: usize,
    flags: u32,
    recorded: bool,
    synchronized: bool,
    closed: bool,
}

#[cfg(unix)]
impl HipEvent {
    /// Creates a timing-enabled HIP event (`HIP_EVENT_DEFAULT`) on `ordinal`.
    pub fn new(driver: Arc<DynamicHipDriver>, ordinal: u16) -> CoreResult<Self> {
        Self::with_flags(driver, ordinal, HIP_EVENT_DEFAULT)
    }

    /// Creates a HIP event with explicit `HIP_EVENT_*` flags on `ordinal`.
    pub fn with_flags(driver: Arc<DynamicHipDriver>, ordinal: u16, flags: u32) -> CoreResult<Self> {
        driver.validate_ordinal(ordinal)?;
        let raw_event = driver.event_create_scoped(ordinal, flags)?;
        Ok(Self {
            driver,
            ordinal,
            raw_event,
            flags,
            recorded: false,
            synchronized: false,
            closed: false,
        })
    }

    #[must_use]
    pub const fn ordinal(&self) -> u16 {
        self.ordinal
    }

    #[must_use]
    pub const fn raw_handle(&self) -> usize {
        self.raw_event
    }

    #[must_use]
    pub const fn flags(&self) -> u32 {
        self.flags
    }

    #[must_use]
    pub const fn is_recorded(&self) -> bool {
        self.recorded
    }

    #[must_use]
    pub const fn is_synchronized(&self) -> bool {
        self.synchronized
    }

    /// Enqueues this event onto `stream` (which must belong to the same device ordinal).
    pub fn record(&mut self, stream: &HipStream) -> CoreResult<()> {
        if stream.ordinal() != self.ordinal {
            return Err(CoreError::Config(
                "HipEvent::record stream device ordinal mismatch",
            ));
        }
        self.synchronized = false;
        self.driver
            .event_record_scoped(self.ordinal, self.raw_event, stream.raw_handle())?;
        self.recorded = true;
        Ok(())
    }

    /// Blocks until the recorded event completes on the device.
    pub fn synchronize(&mut self) -> CoreResult<()> {
        if !self.recorded {
            return Err(CoreError::InvalidLayout(
                "HipEvent::synchronize called before HipEvent::record",
            ));
        }
        self.driver
            .event_synchronize_scoped(self.ordinal, self.raw_event)?;
        self.synchronized = true;
        Ok(())
    }

    /// Computes hardware elapsed milliseconds from `start` to `self` (`self` must be synchronized).
    pub fn elapsed_ms_since(&self, start: &Self) -> CoreResult<f32> {
        if start.ordinal != self.ordinal {
            return Err(CoreError::Config(
                "HipEvent::elapsed_ms_since device ordinal mismatch",
            ));
        }
        if !start.recorded || !self.recorded || !self.synchronized {
            return Err(CoreError::InvalidLayout(
                "HipEvent::elapsed_ms_since requires recorded start and synchronized end events",
            ));
        }
        if (self.flags & HIP_EVENT_DISABLE_TIMING) != 0
            || (start.flags & HIP_EVENT_DISABLE_TIMING) != 0
        {
            return Err(CoreError::Config(
                "HipEvent::elapsed_ms_since called on event created with HIP_EVENT_DISABLE_TIMING",
            ));
        }
        self.driver
            .event_elapsed_ms_scoped(self.ordinal, start.raw_event, self.raw_event)
    }

    /// Explicitly destroys the HIP event handle, isolating it on non-zero return.
    pub fn close(mut self) -> CoreResult<()> {
        self.closed = true;
        let handle = self.raw_event;
        self.raw_event = 0;
        self.driver.event_destroy_scoped(self.ordinal, handle)
    }
}

#[cfg(unix)]
impl Drop for HipEvent {
    fn drop(&mut self) {
        if !self.closed && self.raw_event != 0 {
            let handle = self.raw_event;
            self.raw_event = 0;
            self.closed = true;
            let _ = self.driver.event_destroy_scoped(self.ordinal, handle);
        }
    }
}
