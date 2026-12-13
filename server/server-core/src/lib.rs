//! `tensvode-server-core` — Production HTTP/SSE service host providing trusted `IsolationDomainId`
//! bearer-token authentication, concurrency limiting, real loopback `TcpListener` serving, and strict
//! isolation from internal `engine-sdk::EvalInspectionApi`.

use std::collections::HashMap;
use std::net::{SocketAddr, TcpListener};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::IsolationDomainId;
use tensvode_engine_builder::EngineBuilder;
use tensvode_engine_core::TensvodeEngine;
use tensvode_server_http::{
    DEFAULT_MAX_HTTP_BODY_BYTES, HttpResponseFrame, dispatch_http_request,
    serve_http11_tcp_connection,
};

#[derive(Clone)]
pub struct TensvodeServer {
    engine: TensvodeEngine,
    api_key_domains: Arc<HashMap<String, IsolationDomainId>>,
    require_auth: bool,
    max_body_bytes: usize,
    in_flight: Arc<AtomicUsize>,
    max_in_flight: usize,
    draining: Arc<AtomicBool>,
}

impl TensvodeServer {
    #[must_use]
    pub fn new_tier0() -> Self {
        Self {
            engine: EngineBuilder::new().build_tier0_fixture(),
            api_key_domains: Arc::new(HashMap::new()),
            require_auth: false,
            max_body_bytes: DEFAULT_MAX_HTTP_BODY_BYTES,
            in_flight: Arc::new(AtomicUsize::new(0)),
            max_in_flight: 128,
            draining: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Configures trusted bearer token -> private `IsolationDomainId` authentication mapping.
    #[must_use]
    pub fn with_tenant_tokens(mut self, tokens: HashMap<String, IsolationDomainId>) -> Self {
        self.api_key_domains = Arc::new(tokens);
        self.require_auth = true;
        self
    }

    pub fn initiate_drain(&self) {
        self.draining.store(true, Ordering::SeqCst);
    }

    pub fn authenticate_bearer(&self, token: Option<&str>) -> CoreResult<IsolationDomainId> {
        if !self.require_auth {
            if let Some(tok) = token {
                if let Some(&dom) = self.api_key_domains.get(tok) {
                    return Ok(dom);
                }
            }
            return Ok(IsolationDomainId::authorized_public());
        }
        let Some(tok) = token else {
            return Err(CoreError::Config("missing Bearer authentication token"));
        };
        self.api_key_domains
            .get(tok)
            .copied()
            .ok_or(CoreError::Config("invalid or revoked tenant Bearer token"))
    }

    #[must_use]
    pub fn handle(&self, method: &str, path: &str, body: &[u8]) -> HttpResponseFrame {
        if self.draining.load(Ordering::SeqCst) && path != "/healthz" {
            return HttpResponseFrame {
                status_code: 503,
                content_type: "application/json",
                body: r#"{"error":"server draining"}"#.to_string(),
            };
        }
        dispatch_http_request(&self.engine, method, path, body)
    }

    /// Binds a real `std::net::TcpListener` (`addr` e.g. `127.0.0.1:0`) and serves `max_requests`
    /// connections synchronously/deterministically (ideal for bounded daemon loops and live TCP tests).
    pub fn bind_loopback_listener(&self, addr: &str) -> CoreResult<(TcpListener, SocketAddr)> {
        let listener = TcpListener::bind(addr).map_err(|e| CoreError::IoError(e.to_string()))?;
        let local = listener
            .local_addr()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        Ok((listener, local))
    }

    pub fn accept_and_serve_once(&self, listener: &TcpListener) -> CoreResult<()> {
        let (socket, _) = listener
            .accept()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        let prev = self.in_flight.fetch_add(1, Ordering::SeqCst);
        if prev >= self.max_in_flight || self.draining.load(Ordering::SeqCst) {
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            return Err(CoreError::ResourceExhausted(
                "server concurrency limit reached or server draining",
            ));
        }
        let res = serve_http11_tcp_connection(socket, &self.engine, self.max_body_bytes, |tok| {
            self.authenticate_bearer(tok)
        });
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        res
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::thread;

    #[test]
    fn server_exposes_health_metrics_and_security_routes_without_eval_inspection_routes() {
        let srv = TensvodeServer::new_tier0();
        assert_eq!(srv.handle("GET", "/healthz", b"").status_code, 200);
        assert_eq!(
            srv.handle("POST", "/v1/tv/classify", b"ALERT root login")
                .status_code,
            200
        );
        assert_eq!(srv.handle("GET", "/metrics", b"").status_code, 200);

        for forbidden in [
            "/v1/tv/inspect",
            "/v1/eval/activations",
            "/debug/hidden_tap",
        ] {
            assert_eq!(srv.handle("POST", forbidden, b"ALERT").status_code, 404);
        }
    }

    #[test]
    fn real_tcp_socket_serves_authenticated_classify_and_sse_chat_completions() {
        let mut tokens = HashMap::new();
        tokens.insert(
            "tv_tenant_alpha".to_string(),
            IsolationDomainId::try_private(77).unwrap(),
        );
        let srv = TensvodeServer::new_tier0().with_tenant_tokens(tokens);
        let (listener, addr) = srv.bind_loopback_listener("127.0.0.1:0").unwrap();

        let srv_bg = srv.clone();
        let handle = thread::spawn(move || {
            // Serve 3 live TCP requests: 1 unauthorized (401), 1 authorized classify (200), 1 authorized SSE stream (200)
            for _ in 0..3 {
                srv_bg.accept_and_serve_once(&listener).unwrap();
            }
        });

        // 1. Unauthorized request -> 401
        {
            let mut client = TcpStream::connect(addr).unwrap();
            client
                .write_all(b"POST /v1/tv/classify HTTP/1.1\r\nContent-Length: 5\r\n\r\nALERT")
                .unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            assert!(resp.starts_with("HTTP/1.1 401"));
        }

        // 2. Authorized tenant classify -> 200 JSON
        {
            let mut client = TcpStream::connect(addr).unwrap();
            client
                .write_all(
                    b"POST /v1/tv/classify HTTP/1.1\r\nAuthorization: Bearer tv_tenant_alpha\r\nContent-Length: 10\r\n\r\nALERT root",
                )
                .unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            assert!(resp.starts_with("HTTP/1.1 200 OK"));
            assert!(resp.contains("\"anomaly_score\":"));
        }

        // 3. Authorized SSE streaming `/v1/chat/completions` -> 200 `text/event-stream` with `data: [DONE]`
        {
            let mut client = TcpStream::connect(addr).unwrap();
            client
                .write_all(
                    b"POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer tv_tenant_alpha\r\nContent-Length: 5\r\n\r\nALERT",
                )
                .unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            assert!(resp.contains("Content-Type: text/event-stream"));
            assert!(resp.contains("data: [DONE]"));
        }

        handle.join().unwrap();
    }
}
