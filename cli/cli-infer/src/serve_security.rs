//! Production HTTP security hardening and OpenMetrics/Prometheus `/metrics` for `tv serve`:
//! - DNS-rebinding defense validating HTTP `Host` headers against loopback / bound host.
//! - `--access local|lan` bind policy with CSPRNG 128-bit `tvk_<32 hex>` auto-key on `lan`.
//! - Constant-time API key verification (`Authorization: Bearer <key>` or `x-api-key: <key>`).
//! - Strict opt-in CORS (`--cors-origin <origin>`), emitting zero wildcard `*` headers by default.
//! - Prometheus `/metrics` (`text/plain; version=0.0.4`) exposing uptime, request counters,
//!   active slots/KV tokens, 1M context baseline, prefix cache hits, and token totals.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, TcpStream};
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult};

use super::{
    ServeRuntimeOptions, ServerState, write_http_response, write_json_error, write_json_string,
};

/// Environment variable supplying an API key for `tv serve`.
pub const ENV_SERVE_API_KEY: &str = "TV_SERVE_API_KEY";

thread_local! {
    static ACTIVE_CORS_ORIGIN: RefCell<Option<String>> = const { RefCell::new(None) };
    static ACTIVE_REALTIME_ADVERTISE: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Network exposure mode for `tv serve --access <local|lan>`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ServeAccessMode {
    /// Loopback-only (`127.0.0.1`), API key optional unless `--api-key` / `TV_SERVE_API_KEY` set.
    #[default]
    Local,
    /// LAN-accessible (`0.0.0.0`), auto-generating a 128-bit `tvk_<32 hex>` API key if none given.
    Lan,
}

impl ServeAccessMode {
    /// Parses `"local"` or `"lan"` (ASCII case-insensitive, whitespace trimmed).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "local" => Some(Self::Local),
            "lan" => Some(Self::Lan),
            _ => None,
        }
    }

    /// Returns the default bind address for this access mode when `--host` is omitted.
    #[must_use]
    pub const fn default_bind_host(self) -> &'static str {
        match self {
            Self::Local => "127.0.0.1",
            Self::Lan => "0.0.0.0",
        }
    }

    /// Returns the canonical lowercase label (`"local"` or `"lan"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Lan => "lan",
        }
    }
}

/// Runtime HTTP security configuration for `tv serve`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServeSecurityConfig {
    pub access: ServeAccessMode,
    pub bind_host: String,
    pub bind_port: Option<u16>,
    pub api_key: Option<String>,
    pub api_key_auto_generated: bool,
    pub cors_origin: Option<String>,
    pub enforce_host_check: bool,
}

impl Default for ServeSecurityConfig {
    fn default() -> Self {
        Self {
            access: ServeAccessMode::Local,
            bind_host: "127.0.0.1".to_string(),
            bind_port: None,
            api_key: None,
            api_key_auto_generated: false,
            cors_origin: None,
            enforce_host_check: true,
        }
    }
}

impl ServeSecurityConfig {
    /// Builds a hardened security configuration from `ServeRuntimeOptions` and the bound socket.
    pub fn from_runtime_options(
        bind_host: &str,
        bind_port: u16,
        opts: &ServeRuntimeOptions,
    ) -> CoreResult<Self> {
        let env_key = std::env::var(ENV_SERVE_API_KEY).ok();
        Self::from_parts(
            opts.access,
            bind_host,
            Some(bind_port),
            opts.api_key.as_deref(),
            env_key.as_deref(),
            opts.cors_origin.as_deref(),
        )
    }

    /// Deterministic constructor (accepting an explicit env key lookup for unit tests).
    pub fn from_parts(
        access: ServeAccessMode,
        bind_host: &str,
        bind_port: Option<u16>,
        explicit_api_key: Option<&str>,
        env_api_key: Option<&str>,
        cors_origin: Option<&str>,
    ) -> CoreResult<Self> {
        let (api_key, api_key_auto_generated) =
            resolve_effective_api_key(access, explicit_api_key, env_api_key)?;
        let normalized_cors = cors_origin
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        Ok(Self {
            access,
            bind_host: bind_host.trim().to_string(),
            bind_port,
            api_key,
            api_key_auto_generated,
            cors_origin: normalized_cors,
            enforce_host_check: true,
        })
    }

    /// Validates an HTTP `Host` header against DNS-rebinding attacks.
    ///
    /// Allows `localhost`, `127.0.0.1`, `[::1]`, or the configured `bind_host` with any valid
    /// port (plus private/LAN IP literals when `--access lan` binds a wildcard address).
    /// Rejects spoofed/attacker hostnames (e.g. `evil.com`, `attacker.local`) and duplicate
    /// `Host` headers. Missing `Host` is permitted ONLY for raw `HTTP/1.0` requests.
    #[must_use]
    pub fn is_host_allowed(
        &self,
        http_version: &str,
        host_header: Option<&str>,
        duplicate_host: bool,
    ) -> bool {
        if !self.enforce_host_check {
            return true;
        }
        if duplicate_host {
            return false;
        }
        let Some(raw) = host_header else {
            return http_version.eq_ignore_ascii_case("HTTP/1.0");
        };
        let Some(host_only) = parse_and_validate_host_header(raw) else {
            return false;
        };
        let host_lower = host_only.to_ascii_lowercase();
        if is_loopback_host(&host_lower) {
            return true;
        }
        let bind_norm = normalize_bind_host(&self.bind_host);
        if !bind_norm.is_empty() && !is_wildcard_bind(&bind_norm) && host_lower == bind_norm {
            return true;
        }
        if self.access == ServeAccessMode::Lan && is_wildcard_bind(&bind_norm) {
            if let Ok(ip) = host_lower.parse::<IpAddr>() {
                return is_lan_or_loopback_ip(ip);
            }
        }
        false
    }

    /// Returns the exact `Access-Control-Allow-Origin` value to emit for `request_origin`,
    /// or `None` when `--cors-origin` is unset or does not match `request_origin`.
    #[must_use]
    pub fn matched_cors_origin<'a>(&'a self, request_origin: Option<&str>) -> Option<&'a str> {
        let configured = self.cors_origin.as_deref()?;
        let req_origin = request_origin.map(str::trim).filter(|s| !s.is_empty())?;
        if configured == "*" || configured == req_origin {
            Some(configured)
        } else {
            None
        }
    }

    /// Verifies constant-time API key authentication when an API key is active.
    ///
    /// Always permits `GET /health` and `OPTIONS` preflight unauthenticated; enforces
    /// constant-time matching on `Authorization: Bearer <key>` or `x-api-key: <key>`
    /// across all other routes.
    #[must_use]
    pub fn is_authorized(
        &self,
        method: &str,
        path: &str,
        headers: &HashMap<String, String>,
    ) -> bool {
        let Some(expected) = self.api_key.as_deref() else {
            return true;
        };
        if (method == "GET" && path == "/health") || method == "OPTIONS" {
            return true;
        }
        let bearer = headers
            .get("authorization")
            .and_then(|v| extract_bearer_token(v));
        let x_api_key = headers
            .get("x-api-key")
            .map(|v| v.trim())
            .filter(|v| !v.is_empty());

        match (bearer, x_api_key) {
            (Some(b), Some(x)) => {
                constant_time_eq(b.as_bytes(), expected.as_bytes())
                    && constant_time_eq(x.as_bytes(), expected.as_bytes())
            }
            (Some(b), None) => constant_time_eq(b.as_bytes(), expected.as_bytes()),
            (None, Some(x)) => constant_time_eq(x.as_bytes(), expected.as_bytes()),
            (None, None) => false,
        }
    }
}

/// Constant-time byte-slice equality preventing timing side-channels on API key checks.
#[must_use]
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let ba = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(ba ^ bb);
    }
    black_box(diff) == 0
}

/// Generates a 128-bit CSPRNG API key formatted as `tvk_<32 lowercase hex chars>`.
pub fn generate_api_key() -> CoreResult<String> {
    let mut bytes = [0_u8; 16];
    fill_csprng_bytes(&mut bytes)?;
    let mut out = String::with_capacity(4 + 32);
    out.push_str("tvk_");
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    Ok(out)
}

fn fill_csprng_bytes(dest: &mut [u8]) -> CoreResult<()> {
    #[cfg(unix)]
    {
        use std::fs::File;
        use std::io::Read;
        let mut f = File::open("/dev/urandom")
            .map_err(|e| CoreError::IoError(format!("failed to open /dev/urandom: {e}")))?;
        f.read_exact(dest)
            .map_err(|e| CoreError::IoError(format!("failed to read CSPRNG bytes: {e}")))?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        let mut off = 0_usize;
        while off < dest.len() {
            let mut h = RandomState::new().build_hasher();
            h.write_usize(off);
            let word = h.finish().to_le_bytes();
            let take = (dest.len() - off).min(word.len());
            dest[off..off + take].copy_from_slice(&word[..take]);
            off += take;
        }
        Ok(())
    }
}

/// Resolves the active API key and whether it was auto-generated for `--access lan`.
pub fn resolve_effective_api_key(
    access: ServeAccessMode,
    explicit_api_key: Option<&str>,
    env_api_key: Option<&str>,
) -> CoreResult<(Option<String>, bool)> {
    if let Some(key) = explicit_api_key.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok((Some(key.to_string()), false));
    }
    if let Some(key) = env_api_key.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok((Some(key.to_string()), false));
    }
    if access == ServeAccessMode::Lan {
        return Ok((Some(generate_api_key()?), true));
    }
    Ok((None, false))
}

fn extract_bearer_token(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    let (scheme, rest) = trimmed.split_once(char::is_whitespace)?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = rest.trim();
    (!token.is_empty()).then_some(token)
}

fn parse_and_validate_host_header(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed
        .bytes()
        .any(|b| b <= 0x20 || b == 0x7f || matches!(b, b'/' | b'\\' | b'@' | b',' | b'?' | b'#'))
    {
        return None;
    }
    if let Some(after_open) = trimmed.strip_prefix('[') {
        let close = after_open.find(']')?;
        let ipv6_str = &after_open[..close];
        ipv6_str.parse::<Ipv6Addr>().ok()?;
        let tail = &after_open[close + 1..];
        if !tail.is_empty() {
            let port_str = tail.strip_prefix(':')?;
            let port = port_str.parse::<u16>().ok()?;
            if port == 0 {
                return None;
            }
        }
        return Some(ipv6_str);
    }
    if let Some((host, port_str)) = trimmed.split_once(':') {
        if host.is_empty() || port_str.contains(':') {
            return None;
        }
        let port = port_str.parse::<u16>().ok()?;
        if port == 0 {
            return None;
        }
        Some(host)
    } else {
        Some(trimmed)
    }
}

fn normalize_bind_host(raw: &str) -> String {
    let trimmed = raw.trim();
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    unbracketed.to_ascii_lowercase()
}

fn is_loopback_host(host_lower: &str) -> bool {
    matches!(host_lower, "localhost" | "127.0.0.1" | "::1")
}

fn is_wildcard_bind(bind_norm: &str) -> bool {
    matches!(bind_norm, "0.0.0.0" | "::")
}

fn is_lan_or_loopback_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_lan_or_loopback_v4(v4),
        IpAddr::V6(v6) => is_lan_or_loopback_v6(v6),
    }
}

fn is_lan_or_loopback_v4(v4: Ipv4Addr) -> bool {
    let oct = v4.octets();
    v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_unspecified()
        || (oct[0] == 100 && (64..=127).contains(&oct[1]))
}

fn is_lan_or_loopback_v6(v6: Ipv6Addr) -> bool {
    let seg0 = v6.segments()[0];
    v6.is_loopback()
        || v6.is_unspecified()
        || (seg0 & 0xfe00) == 0xfc00
        || (seg0 & 0xffc0) == 0xfe80
}

/// RAII thread-local guard binding the active opt-in CORS origin for the current HTTP request.
pub(super) struct CorsHeaderGuard {
    prev: Option<String>,
}

impl CorsHeaderGuard {
    #[must_use]
    pub(super) fn enter(origin: Option<&str>) -> Self {
        let next = origin.map(str::to_string);
        let prev = ACTIVE_CORS_ORIGIN.with(|slot| slot.borrow_mut().replace_opt(next));
        Self { prev }
    }
}

impl Drop for CorsHeaderGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE_CORS_ORIGIN.with(|slot| {
            *slot.borrow_mut() = prev;
        });
    }
}

trait OptionReplaceExt<T> {
    fn replace_opt(&mut self, next: Option<T>) -> Option<T>;
}

impl<T> OptionReplaceExt<T> for Option<T> {
    fn replace_opt(&mut self, next: Option<T>) -> Option<T> {
        std::mem::replace(self, next)
    }
}

/// RAII thread-local guard advertising active realtime transports (`X-Tensvode-Realtime`)
/// on HTTP/SSE responses so local voice clients (such as Aura) can passively upgrade to
/// `tv-tcp/v1` without an extra `/health` round trip.
pub(super) struct RealtimeHeaderGuard {
    prev: Option<String>,
}

impl RealtimeHeaderGuard {
    #[must_use]
    pub(super) fn enter(tcp_ws_ready: bool, quic_udp_ready: bool) -> Self {
        let next = match (tcp_ws_ready, quic_udp_ready) {
            (true, true) => Some("tv-tcp/v1, tv-quic/v1".to_string()),
            (true, false) => Some("tv-tcp/v1".to_string()),
            (false, true) => Some("tv-quic/v1".to_string()),
            (false, false) => None,
        };
        let prev = ACTIVE_REALTIME_ADVERTISE.with(|slot| slot.borrow_mut().replace_opt(next));
        Self { prev }
    }
}

impl Drop for RealtimeHeaderGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE_REALTIME_ADVERTISE.with(|slot| {
            *slot.borrow_mut() = prev;
        });
    }
}

/// Formats opt-in CORS response headers when `--cors-origin` matched the incoming `Origin`,
/// plus `X-Tensvode-Realtime` when binary realtime transports are enabled.
#[must_use]
pub(super) fn format_active_cors_headers() -> String {
    let mut out = ACTIVE_CORS_ORIGIN.with(|slot| match slot.borrow().as_deref() {
        Some(origin) => format!(
            "Access-Control-Allow-Origin: {origin}\r\nVary: Origin\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n"
        ),
        None => String::new(),
    });
    ACTIVE_REALTIME_ADVERTISE.with(|slot| {
        if let Some(adv) = slot.borrow().as_deref() {
            out.push_str("X-Tensvode-Realtime: ");
            out.push_str(adv);
            out.push_str("\r\n");
        }
    });
    out
}

/// Writes an HTTP 403 Forbidden DNS-rebinding rejection response.
pub(super) fn write_dns_rebinding_error(stream: &mut TcpStream) {
    write_json_error(
        stream,
        403,
        "Forbidden",
        "Host header rejected by DNS-rebinding protection",
        "dns_rebinding_blocked",
    );
}

/// Writes an HTTP 401 Unauthorized response (Anthropic error envelope on `/v1/messages*`).
pub(super) fn write_auth_error(stream: &mut TcpStream, path: &str) {
    let body = if path == "/v1/messages" || path == "/v1/messages/count_tokens" {
        let mut out = String::from(
            "{\"type\":\"error\",\"error\":{\"type\":\"authentication_error\",\"message\":",
        );
        write_json_string(&mut out, "invalid or missing API key");
        out.push_str("}}");
        out
    } else {
        let mut out = String::from("{\"error\":{\"message\":");
        write_json_string(&mut out, "invalid or missing API key");
        out.push_str(",\"type\":\"authentication_error\"}}");
        out
    };
    write_http_response(
        stream,
        401,
        "Unauthorized",
        "application/json",
        body.as_bytes(),
    );
}

/// Handles `OPTIONS` CORS preflight cleanly (emitting CORS headers ONLY when `--cors-origin`
/// matched the incoming `Origin` header).
pub(super) fn handle_options_preflight(stream: &mut TcpStream) {
    write_http_response(stream, 204, "No Content", "text/plain", b"");
}

/// Formats Prometheus / OpenMetrics `0.0.4` metrics combining existing scheduler batch metrics
/// and server-level `tensvode_*` gauges/counters (uptime, request outcomes, active slots/KV,
/// 1M context baseline, prefix cache hits, prefill/decode token totals).
#[must_use]
pub(super) fn format_prometheus_metrics(state: &ServerState, started_at: Instant) -> String {
    let snap = state.batch_scheduler().snapshot();
    let mut out = snap.to_prometheus_text();
    let uptime_secs = started_at.elapsed().as_secs_f64();
    let _ = writeln!(
        out,
        "# HELP tensvode_uptime_seconds Server process uptime in seconds.\n# TYPE tensvode_uptime_seconds gauge\ntensvode_uptime_seconds {uptime_secs:.3}"
    );
    let rows: [(&str, &str, &str, u64); 10] = [
        (
            "tensvode_requests_completed_total",
            "counter",
            "Total completed inference requests.",
            snap.completed_requests,
        ),
        (
            "tensvode_requests_rejected_total",
            "counter",
            "Total rejected inference requests (e.g. KV budget or queue overflow).",
            snap.rejected_requests,
        ),
        (
            "tensvode_requests_aborted_total",
            "counter",
            "Total aborted or client-disconnected inference requests.",
            snap.aborted_requests,
        ),
        (
            "tensvode_active_slots",
            "gauge",
            "Currently active inference batch slots.",
            snap.active_slots as u64,
        ),
        (
            "tensvode_active_kv_tokens",
            "gauge",
            "Currently reserved KV cache tokens across active slots.",
            snap.active_kv_tokens as u64,
        ),
        (
            "tensvode_kv_budget_tokens",
            "gauge",
            "Configured KV token admission budget.",
            snap.kv_budget_tokens as u64,
        ),
        (
            "tensvode_context_baseline_tokens",
            "gauge",
            "Configured context baseline in tokens (1M default).",
            snap.context_baseline_tokens as u64,
        ),
        (
            "tensvode_prefix_cache_hits_total",
            "counter",
            "Total confirmed prefix cache hits.",
            snap.prefix_cache_hits,
        ),
        (
            "tensvode_prefill_tokens_total",
            "counter",
            "Total prefill tokens processed.",
            snap.total_prefill_tokens,
        ),
        (
            "tensvode_decode_tokens_total",
            "counter",
            "Total decode tokens generated.",
            snap.total_decode_tokens,
        ),
    ];
    for (name, kind, help, val) in rows {
        let _ = writeln!(
            out,
            "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {val}"
        );
    }
    out
}

/// Handles `GET /metrics` returning `text/plain; version=0.0.4`.
pub(super) fn handle_metrics(stream: &mut TcpStream, state: &ServerState, started_at: Instant) {
    let body = format_prometheus_metrics(state, started_at);
    write_http_response(
        stream,
        200,
        "OK",
        "text/plain; version=0.0.4",
        body.as_bytes(),
    );
}
