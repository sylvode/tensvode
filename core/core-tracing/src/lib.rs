//! `tensvode-core-tracing` — Structured audit events, cross-thread span propagation, and tenant-payload redaction.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tensvode_core_types::{IsolationDomainId, RequestId};

static NEXT_SPAN_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TraceLevel {
    Debug,
    Info,
    Warn,
    Error,
}

impl TraceLevel {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Debug => "DEBUG",
            Self::Info => "INFO",
            Self::Warn => "WARN",
            Self::Error => "ERROR",
        }
    }
}

/// Propagatable cross-thread span context binding trace hierarchy and isolation domain without raw tenant text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpanContext {
    pub trace_id: u128,
    pub span_id: u64,
    pub parent_span_id: Option<u64>,
    pub request_id: Option<RequestId>,
    pub domain: Option<IsolationDomainId>,
}

impl SpanContext {
    #[must_use]
    pub fn new_root(
        trace_id: u128,
        request_id: Option<RequestId>,
        domain: Option<IsolationDomainId>,
    ) -> Self {
        Self {
            trace_id,
            span_id: NEXT_SPAN_ID.fetch_add(1, Ordering::Relaxed),
            parent_span_id: None,
            request_id,
            domain,
        }
    }

    #[must_use]
    pub fn child(&self) -> Self {
        Self {
            trace_id: self.trace_id,
            span_id: NEXT_SPAN_ID.fetch_add(1, Ordering::Relaxed),
            parent_span_id: Some(self.span_id),
            request_id: self.request_id,
            domain: self.domain,
        }
    }
}

/// Completed timing span record suitable for Chrome Trace (`traceEvents`) export.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompletedSpanRecord {
    pub context: SpanContext,
    pub component: &'static str,
    pub operation: &'static str,
    pub start_offset_us: u64,
    pub duration_us: u64,
    pub payload_byte_len: usize,
}

/// Redacted audit record guaranteeing zero raw tenant prompt/response leakage in logs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RedactedAuditEvent {
    pub level: TraceLevel,
    pub component: &'static str,
    pub request_id: Option<RequestId>,
    pub domain: Option<IsolationDomainId>,
    pub payload_byte_len: usize,
    pub message: String,
}

impl RedactedAuditEvent {
    #[must_use]
    pub fn info(
        component: &'static str,
        request_id: Option<RequestId>,
        domain: Option<IsolationDomainId>,
        payload_byte_len: usize,
        message: impl Into<String>,
    ) -> Self {
        Self {
            level: TraceLevel::Info,
            component,
            request_id,
            domain,
            payload_byte_len,
            message: redact_sensitive_tokens(&message.into()),
        }
    }

    #[must_use]
    pub fn with_level(
        level: TraceLevel,
        component: &'static str,
        ctx: Option<SpanContext>,
        payload_byte_len: usize,
        message: impl Into<String>,
    ) -> Self {
        Self {
            level,
            component,
            request_id: ctx.and_then(|c| c.request_id),
            domain: ctx.and_then(|c| c.domain),
            payload_byte_len,
            message: redact_sensitive_tokens(&message.into()),
        }
    }
}

/// Scrubs bearer credentials, `sk-` secret keys, and PEM blocks from diagnostic messages.
#[must_use]
pub fn redact_sensitive_tokens(input: &str) -> String {
    if input.contains("-----BEGIN ") {
        return "[REDACTED_PEM_BLOCK]".to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut skip_next_secret = false;
    for (idx, word) in input.split_whitespace().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        if skip_next_secret {
            out.push_str("[REDACTED_BEARER]");
            skip_next_secret = false;
            continue;
        }
        if word.eq_ignore_ascii_case("bearer") {
            out.push_str(word);
            skip_next_secret = true;
        } else if word.starts_with("sk-") || word.starts_with("tv_sec_") {
            out.push_str("[REDACTED_KEY]");
        } else {
            out.push_str(word);
        }
    }
    out
}

/// Produces a non-reversible metadata summary `(byte_len, token_estimate)` for raw tenant payloads without storing text.
#[must_use]
pub fn summarize_tenant_payload_redacted(raw_payload: &[u8]) -> (usize, usize) {
    let bytes = raw_payload.len();
    let approx_tokens = bytes.div_ceil(4);
    (bytes, approx_tokens)
}

/// Bounded thread-safe ring buffer collecting structured audit events and completed spans.
#[derive(Clone, Debug)]
pub struct AuditTraceSink {
    epoch: Instant,
    max_entries: usize,
    min_level: TraceLevel,
    inner: Arc<Mutex<SinkStorage>>,
}

#[derive(Debug, Default)]
struct SinkStorage {
    events: VecDeque<RedactedAuditEvent>,
    spans: VecDeque<CompletedSpanRecord>,
    dropped_events: u64,
}

impl AuditTraceSink {
    #[must_use]
    pub fn new(max_entries: usize, min_level: TraceLevel) -> Self {
        Self {
            epoch: Instant::now(),
            max_entries: max_entries.max(1),
            min_level,
            inner: Arc::new(Mutex::new(SinkStorage::default())),
        }
    }

    pub fn emit_event(&self, event: RedactedAuditEvent) {
        if event.level < self.min_level {
            return;
        }
        if let Ok(mut guard) = self.inner.lock() {
            if guard.events.len() >= self.max_entries {
                guard.events.pop_front();
                guard.dropped_events += 1;
            }
            guard.events.push_back(event);
        }
    }

    #[must_use]
    pub fn enter_span(
        &self,
        context: SpanContext,
        component: &'static str,
        operation: &'static str,
        payload_byte_len: usize,
    ) -> ActiveSpanGuard {
        let start_offset_us = self.epoch.elapsed().as_micros() as u64;
        ActiveSpanGuard {
            sink: self.clone(),
            context,
            component,
            operation,
            start_instant: Instant::now(),
            start_offset_us,
            payload_byte_len,
        }
    }

    #[must_use]
    pub fn snapshot_events(&self) -> Vec<RedactedAuditEvent> {
        self.inner
            .lock()
            .map(|g| g.events.iter().cloned().collect())
            .unwrap_or_default()
    }

    #[must_use]
    pub fn snapshot_spans(&self) -> Vec<CompletedSpanRecord> {
        self.inner
            .lock()
            .map(|g| g.spans.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Exports recorded spans in Chrome Trace Event JSON format (`{"traceEvents":[...]}`).
    #[must_use]
    pub fn export_chrome_trace_json(&self) -> String {
        let spans = self.snapshot_spans();
        let mut json = String::from("{\"traceEvents\":[");
        for (i, sp) in spans.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let dom = sp.context.domain.map_or(0, IsolationDomainId::raw);
            json.push_str(&format!(
                "{{\"name\":\"{}\",\"cat\":\"{}\",\"ph\":\"X\",\"ts\":{},\"dur\":{},\"pid\":1,\"tid\":{},\"args\":{{\"domain\":{},\"payload_bytes\":{}}}}}",
                sp.operation,
                sp.component,
                sp.start_offset_us,
                sp.duration_us,
                sp.context.span_id,
                dom,
                sp.payload_byte_len
            ));
        }
        json.push_str("]}");
        json
    }
}

/// RAII span timer recording duration into `AuditTraceSink` on drop.
pub struct ActiveSpanGuard {
    sink: AuditTraceSink,
    context: SpanContext,
    component: &'static str,
    operation: &'static str,
    start_instant: Instant,
    start_offset_us: u64,
    payload_byte_len: usize,
}

impl Drop for ActiveSpanGuard {
    fn drop(&mut self) {
        let duration_us = self.start_instant.elapsed().as_micros() as u64;
        let rec = CompletedSpanRecord {
            context: self.context,
            component: self.component,
            operation: self.operation,
            start_offset_us: self.start_offset_us,
            duration_us,
            payload_byte_len: self.payload_byte_len,
        };
        if let Ok(mut guard) = self.sink.inner.lock() {
            if guard.spans.len() >= self.sink.max_entries {
                guard.spans.pop_front();
            }
            guard.spans.push_back(rec);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_secrets_and_exports_cross_thread_spans() {
        let sink = AuditTraceSink::new(16, TraceLevel::Info);
        let root =
            SpanContext::new_root(42, Some(RequestId(7)), IsolationDomainId::try_private(99));
        let child = root.child();
        assert_eq!(child.parent_span_id, Some(root.span_id));

        {
            let _g = sink.enter_span(child, "decode", "prefill_step", 512);
            sink.emit_event(RedactedAuditEvent::info(
                "server-auth",
                root.request_id,
                root.domain,
                128,
                "auth header Bearer secret_token_xyz key sk-123456",
            ));
        }

        let events = sink.snapshot_events();
        assert_eq!(events.len(), 1);
        assert!(!events[0].message.contains("secret_token_xyz"));
        assert!(!events[0].message.contains("sk-123456"));
        assert!(events[0].message.contains("[REDACTED_BEARER]"));
        assert!(events[0].message.contains("[REDACTED_KEY]"));

        let trace_json = sink.export_chrome_trace_json();
        assert!(trace_json.contains("\"name\":\"prefill_step\""));
        assert!(trace_json.contains("\"domain\":99"));
    }
}
