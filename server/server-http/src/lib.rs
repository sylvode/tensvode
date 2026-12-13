//! `tensvode-server-http` — Pure-Rust HTTP/1.1 TCP wire parser, body-size hard limiter,
//! chunked `text/event-stream` SSE socket responder, and route dispatcher strictly unmounting
//! `EvalInspectionApi` (`404 Not Found`).

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::time::Duration;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::IsolationDomainId;
use tensvode_engine_core::{GenerateRequest, LengthOverflowPolicy, SamplingParams, TensvodeEngine};
use tensvode_server_api::{
    handle_tv_classify_json, handle_tv_embed_json, handle_tv_redact_json, handle_tv_rerank_lines,
};
use tensvode_server_openai::{
    handle_chat_completions_sse_for_domain, handle_openai_completions_json,
    handle_openai_embeddings, handle_openai_models_list,
};
use tensvode_server_stream::bounded_sse_channel;

pub const DEFAULT_MAX_HTTP_BODY_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedHttpRequest {
    pub method: String,
    pub path: String,
    pub bearer_token: Option<String>,
    pub body: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpResponseFrame {
    pub status_code: u16,
    pub content_type: &'static str,
    pub body: String,
}

impl HttpResponseFrame {
    #[must_use]
    pub const fn status_reason(code: u16) -> &'static str {
        match code {
            200 => "OK",
            400 => "Bad Request",
            401 => "Unauthorized",
            404 => "Not Found",
            413 => "Payload Too Large",
            422 => "Unprocessable Entity",
            _ => "Internal Server Error",
        }
    }

    #[must_use]
    pub fn to_http11_wire_bytes(&self) -> Vec<u8> {
        self.to_http11_wire_bytes_with_connection(false)
    }

    #[must_use]
    pub fn to_http11_wire_bytes_with_connection(&self, keep_alive: bool) -> Vec<u8> {
        let reason = Self::status_reason(self.status_code);
        let conn_hdr = if keep_alive { "keep-alive" } else { "close" };
        format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: {}\r\n\r\n{}",
            self.status_code,
            reason,
            self.content_type,
            self.body.len(),
            conn_hdr,
            self.body
        )
        .into_bytes()
    }
}

/// Connection-level HTTP/1.1 limits and socket timeout configuration for Keep-Alive serving.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpConnectionConfig {
    pub max_body_bytes: usize,
    pub read_timeout: Option<Duration>,
    pub write_timeout: Option<Duration>,
    pub max_keepalive_requests: usize,
}

impl Default for HttpConnectionConfig {
    fn default() -> Self {
        Self {
            max_body_bytes: DEFAULT_MAX_HTTP_BODY_BYTES,
            read_timeout: Some(Duration::from_secs(30)),
            write_timeout: Some(Duration::from_secs(30)),
            max_keepalive_requests: 100,
        }
    }
}

enum ReadRequestResult {
    Request {
        request: ParsedHttpRequest,
        keep_alive: bool,
    },
    Eof,
    TimedOut,
}

fn read_chunked_body<R: BufRead>(reader: &mut R, max_body_bytes: usize) -> CoreResult<Vec<u8>> {
    let mut body = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader
            .read_line(&mut size_line)
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        if n == 0 {
            return Err(CoreError::InvalidLayout(
                "unexpected EOF while reading HTTP chunk size",
            ));
        }
        let trimmed = size_line.trim_end_matches(['\r', '\n']);
        let hex_part = trimmed.split(';').next().unwrap_or("").trim();
        if hex_part.is_empty() {
            return Err(CoreError::InvalidLayout("empty HTTP chunk size"));
        }
        let chunk_size = usize::from_str_radix(hex_part, 16)
            .map_err(|_| CoreError::InvalidLayout("malformed HTTP chunk size"))?;

        if chunk_size == 0 {
            for _ in 0..64 {
                let mut trailer = String::new();
                let tn = reader
                    .read_line(&mut trailer)
                    .map_err(|e| CoreError::IoError(e.to_string()))?;
                if tn == 0 || trailer == "\r\n" || trailer == "\n" {
                    break;
                }
            }
            return Ok(body);
        }

        let new_len = body
            .len()
            .checked_add(chunk_size)
            .ok_or(CoreError::ResourceExhausted(
                "HTTP chunked body size overflow",
            ))?;
        if new_len > max_body_bytes {
            return Err(CoreError::ResourceExhausted(
                "HTTP chunked request body exceeds hard body cap",
            ));
        }
        let start = body.len();
        body.resize(new_len, 0);
        reader
            .read_exact(&mut body[start..new_len])
            .map_err(|e| CoreError::IoError(e.to_string()))?;

        let mut crlf = [0_u8; 2];
        reader
            .read_exact(&mut crlf)
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        if crlf != *b"\r\n" {
            return Err(CoreError::InvalidLayout(
                "missing CRLF terminator after HTTP chunk payload",
            ));
        }
    }
}

fn read_http11_request_from_buf<R: BufRead>(
    reader: &mut R,
    max_body_bytes: usize,
) -> CoreResult<ReadRequestResult> {
    let mut req_line = String::new();
    let n = match reader.read_line(&mut req_line) {
        Ok(n) => n,
        Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
            return Ok(ReadRequestResult::TimedOut);
        }
        Err(e) => return Err(CoreError::IoError(e.to_string())),
    };
    if n == 0 {
        return Ok(ReadRequestResult::Eof);
    }
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or(CoreError::InvalidLayout("missing HTTP method"))?
        .to_string();
    let path = parts
        .next()
        .ok_or(CoreError::InvalidLayout("missing HTTP request path"))?
        .to_string();
    let version = parts.next().unwrap_or("HTTP/1.1");
    let mut keep_alive = version.eq_ignore_ascii_case("HTTP/1.1");

    let mut content_length: usize = 0;
    let mut is_chunked = false;
    let mut bearer_token: Option<String> = None;
    for _ in 0..128 {
        let mut hline = String::new();
        let hn = reader
            .read_line(&mut hline)
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        if hn == 0 || hline == "\r\n" || hline == "\n" {
            break;
        }
        if let Some((hk, hv)) = hline.split_once(':') {
            let k_trim = hk.trim();
            let v_trim = hv.trim();
            if k_trim.eq_ignore_ascii_case("content-length") {
                content_length = v_trim
                    .parse::<usize>()
                    .map_err(|_| CoreError::InvalidLayout("invalid Content-Length header"))?;
                if content_length > max_body_bytes {
                    return Err(CoreError::ResourceExhausted(
                        "HTTP request Content-Length exceeds hard body cap",
                    ));
                }
            } else if k_trim.eq_ignore_ascii_case("transfer-encoding") {
                if v_trim
                    .split(',')
                    .any(|t| t.trim().eq_ignore_ascii_case("chunked"))
                {
                    is_chunked = true;
                }
            } else if k_trim.eq_ignore_ascii_case("connection") {
                for token in v_trim.split(',') {
                    let t = token.trim();
                    if t.eq_ignore_ascii_case("close") {
                        keep_alive = false;
                    } else if t.eq_ignore_ascii_case("keep-alive") {
                        keep_alive = true;
                    }
                }
            } else if k_trim.eq_ignore_ascii_case("authorization") {
                if let Some(tok) = v_trim
                    .strip_prefix("Bearer ")
                    .or_else(|| v_trim.strip_prefix("bearer "))
                {
                    bearer_token = Some(tok.trim().to_string());
                }
            }
        }
    }

    let body = if is_chunked {
        read_chunked_body(reader, max_body_bytes)?
    } else {
        let mut buf = vec![0_u8; content_length];
        if content_length > 0 {
            reader
                .read_exact(&mut buf)
                .map_err(|e| CoreError::IoError(e.to_string()))?;
        }
        buf
    };

    Ok(ReadRequestResult::Request {
        request: ParsedHttpRequest {
            method,
            path,
            bearer_token,
            body,
        },
        keep_alive,
    })
}

/// Parses an HTTP/1.1 request from a `Read` stream enforcing header count,
/// `Transfer-Encoding: chunked` decoding, and `max_body_bytes` hard ceilings.
pub fn read_http11_request<R: Read>(
    stream: R,
    max_body_bytes: usize,
) -> CoreResult<ParsedHttpRequest> {
    let mut reader = BufReader::new(stream);
    match read_http11_request_from_buf(&mut reader, max_body_bytes)? {
        ReadRequestResult::Request { request, .. } => Ok(request),
        ReadRequestResult::Eof => Err(CoreError::IoError("empty HTTP connection".to_string())),
        ReadRequestResult::TimedOut => Err(CoreError::IoError(
            "HTTP request read timed out".to_string(),
        )),
    }
}

/// Serves one or more sequential HTTP/1.1 requests over a single `TcpStream` using
/// `Connection: keep-alive` until `Connection: close`, clean EOF, idle timeout, or
/// `config.max_keepalive_requests` is reached, applying socket read/write timeouts.
pub fn serve_http11_connection_keepalive<H>(
    mut socket: TcpStream,
    config: &HttpConnectionConfig,
    mut handler: H,
) -> CoreResult<usize>
where
    H: FnMut(&ParsedHttpRequest) -> HttpResponseFrame,
{
    socket
        .set_read_timeout(config.read_timeout)
        .map_err(|e| CoreError::IoError(e.to_string()))?;
    socket
        .set_write_timeout(config.write_timeout)
        .map_err(|e| CoreError::IoError(e.to_string()))?;

    let reader_stream = socket
        .try_clone()
        .map_err(|e| CoreError::IoError(e.to_string()))?;
    let mut reader = BufReader::new(reader_stream);
    let mut served: usize = 0;

    while served < config.max_keepalive_requests {
        match read_http11_request_from_buf(&mut reader, config.max_body_bytes) {
            Ok(ReadRequestResult::Request {
                request,
                keep_alive,
            }) => {
                served += 1;
                let continue_keepalive = keep_alive && served < config.max_keepalive_requests;
                let frame = handler(&request);
                socket
                    .write_all(&frame.to_http11_wire_bytes_with_connection(continue_keepalive))
                    .map_err(|e| CoreError::IoError(e.to_string()))?;
                socket
                    .flush()
                    .map_err(|e| CoreError::IoError(e.to_string()))?;
                if !continue_keepalive {
                    break;
                }
            }
            Ok(ReadRequestResult::Eof) => break,
            Ok(ReadRequestResult::TimedOut) => {
                if served > 0 {
                    break;
                }
                return Err(CoreError::IoError(
                    "HTTP connection read timed out before first request".to_string(),
                ));
            }
            Err(CoreError::ResourceExhausted(msg)) => {
                let frame = HttpResponseFrame {
                    status_code: 413,
                    content_type: "application/json",
                    body: format!(r#"{{"error":"{msg}"}}"#),
                };
                let _ = socket.write_all(&frame.to_http11_wire_bytes_with_connection(false));
                let _ = socket.flush();
                break;
            }
            Err(CoreError::InvalidLayout(msg)) => {
                let frame = HttpResponseFrame {
                    status_code: 400,
                    content_type: "application/json",
                    body: format!(r#"{{"error":"{msg}"}}"#),
                };
                let _ = socket.write_all(&frame.to_http11_wire_bytes_with_connection(false));
                let _ = socket.flush();
                return Err(CoreError::InvalidLayout(msg));
            }
            Err(e) => return Err(e),
        }
    }

    Ok(served)
}

/// Serves a single live `TcpStream` HTTP/1.1 connection; for `/v1/chat/completions`, streams SSE frames
/// live over the TCP socket and immediately triggers `CancellationToken` if socket write fails (TCP disconnect!).
pub fn serve_http11_tcp_connection<F>(
    mut socket: TcpStream,
    engine: &TensvodeEngine,
    max_body_bytes: usize,
    resolve_domain: F,
) -> CoreResult<()>
where
    F: FnOnce(Option<&str>) -> CoreResult<IsolationDomainId>,
{
    let parsed = match read_http11_request(&socket, max_body_bytes) {
        Ok(req) => req,
        Err(CoreError::ResourceExhausted(msg)) => {
            let frame = HttpResponseFrame {
                status_code: 413,
                content_type: "application/json",
                body: format!(r#"{{"error":"{msg}"}}"#),
            };
            let _ = socket.write_all(&frame.to_http11_wire_bytes());
            return Ok(());
        }
        Err(e) => return Err(e),
    };

    let domain = match resolve_domain(parsed.bearer_token.as_deref()) {
        Ok(d) => d,
        Err(e) => {
            let frame = HttpResponseFrame {
                status_code: 401,
                content_type: "application/json",
                body: format!(r#"{{"error":"{e}"}}"#),
            };
            let _ = socket.write_all(&frame.to_http11_wire_bytes());
            return Ok(());
        }
    };

    if parsed.method == "POST" && parsed.path == "/v1/chat/completions" {
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
            )
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        let (prod, client) = bounded_sse_channel(16);
        let cancel = prod.cancel_token().clone();
        let req_payload = if parsed.body.is_empty() {
            b"ALERT".to_vec()
        } else {
            parsed.body
        };
        let req = GenerateRequest {
            request_id: tensvode_core_types::RequestId(99),
            domain,
            prompt: req_payload,
            max_new_tokens: 6,
            sampling: SamplingParams::default(),
            stop_strings: Vec::new(),
            draft_k: 0,
            overflow_policy: LengthOverflowPolicy::RejectOverflow,
            priority: 0,
        };
        let _ = engine.generate_with_callback(&req, &cancel, |delta| {
            let chunk =
                format!("data: {{\"choices\":[{{\"delta\":{{\"content\":{delta:?}}}}}]}}\n\n");
            if socket.write_all(chunk.as_bytes()).is_err() || socket.flush().is_err() {
                drop(client.try_recv());
                cancel.cancel(1);
                return Err(CoreError::Cancelled(
                    "TCP SSE client socket closed mid-stream",
                ));
            }
            Ok(())
        });
        if !cancel.is_cancelled() {
            let _ = socket.write_all(b"data: [DONE]\n\n");
        }
        return Ok(());
    }

    let frame = dispatch_http_request_with_domain(
        engine,
        domain,
        &parsed.method,
        &parsed.path,
        &parsed.body,
    );
    socket
        .write_all(&frame.to_http11_wire_bytes())
        .map_err(|e| CoreError::IoError(e.to_string()))?;
    Ok(())
}

#[must_use]
pub fn dispatch_http_request(
    engine: &TensvodeEngine,
    method: &str,
    path: &str,
    body: &[u8],
) -> HttpResponseFrame {
    dispatch_http_request_with_domain(
        engine,
        IsolationDomainId::authorized_public(),
        method,
        path,
        body,
    )
}

#[must_use]
pub fn dispatch_http_request_with_domain(
    engine: &TensvodeEngine,
    domain: IsolationDomainId,
    method: &str,
    path: &str,
    body: &[u8],
) -> HttpResponseFrame {
    match (method, path) {
        ("GET", "/healthz") | ("GET", "/readyz") => HttpResponseFrame {
            status_code: 200,
            content_type: "application/json",
            body: r#"{"status":"ok"}"#.to_string(),
        },
        ("GET", "/metrics") => {
            let gp = engine.goodput_snapshot();
            HttpResponseFrame {
                status_code: 200,
                content_type: "text/plain; version=0.0.4",
                body: format!(
                    "tensvode_requests_submitted_total {}\ntensvode_requests_admitted_total {}\ntensvode_system_goodput_ratio {:.6}\n",
                    gp.submitted, gp.admitted, gp.system_goodput_ratio
                ),
            }
        }
        ("GET", "/v1/models") => HttpResponseFrame {
            status_code: 200,
            content_type: "application/json",
            body: handle_openai_models_list(engine),
        },
        ("POST", "/v1/tv/classify") => match handle_tv_classify_json(engine, body) {
            Ok(json) => HttpResponseFrame {
                status_code: 200,
                content_type: "application/json",
                body: json,
            },
            Err(e) => HttpResponseFrame {
                status_code: 400,
                content_type: "application/json",
                body: format!(r#"{{"error":"{e}"}}"#),
            },
        },
        ("POST", "/v1/tv/redact") => match handle_tv_redact_json(engine, body) {
            Ok(json) => HttpResponseFrame {
                status_code: 200,
                content_type: "application/json",
                body: json,
            },
            Err(e) => HttpResponseFrame {
                status_code: 400,
                content_type: "application/json",
                body: format!(r#"{{"error":"{e}"}}"#),
            },
        },
        ("POST", "/v1/tv/embed") => match handle_tv_embed_json(engine, body) {
            Ok(json) => HttpResponseFrame {
                status_code: 200,
                content_type: "application/json",
                body: json,
            },
            Err(e) => HttpResponseFrame {
                status_code: 422,
                content_type: "application/json",
                body: format!(r#"{{"error":"{e}"}}"#),
            },
        },
        ("POST", "/v1/tv/rerank") => match handle_tv_rerank_lines(engine, body) {
            Ok(json) => HttpResponseFrame {
                status_code: 200,
                content_type: "application/json",
                body: json,
            },
            Err(e) => HttpResponseFrame {
                status_code: 400,
                content_type: "application/json",
                body: format!(r#"{{"error":"{e}"}}"#),
            },
        },
        ("POST", "/v1/embeddings") => match handle_openai_embeddings(engine, body) {
            Ok(json) => HttpResponseFrame {
                status_code: 200,
                content_type: "application/json",
                body: json,
            },
            Err(e) => HttpResponseFrame {
                status_code: 422,
                content_type: "application/json",
                body: format!(r#"{{"error":"{e}"}}"#),
            },
        },
        ("POST", "/v1/completions") => {
            match handle_openai_completions_json(engine, domain, body, 4) {
                Ok(json) => HttpResponseFrame {
                    status_code: 200,
                    content_type: "application/json",
                    body: json,
                },
                Err(e) => HttpResponseFrame {
                    status_code: 400,
                    content_type: "application/json",
                    body: format!(r#"{{"error":"{e}"}}"#),
                },
            }
        }
        ("POST", "/v1/chat/completions") => {
            let (prod, client) = bounded_sse_channel(64);
            match handle_chat_completions_sse_for_domain(engine, domain, body, 4, &prod) {
                Ok(_) => {
                    let mut stream_body = String::new();
                    while let Some(ev) = client.try_recv() {
                        stream_body.push_str(&ev);
                    }
                    HttpResponseFrame {
                        status_code: 200,
                        content_type: "text/event-stream",
                        body: stream_body,
                    }
                }
                Err(e) => HttpResponseFrame {
                    status_code: 400,
                    content_type: "application/json",
                    body: format!(r#"{{"error":"{e}"}}"#),
                },
            }
        }
        // Any attempt to probe internal hidden activations over HTTP is structurally unmounted (404)!
        _ => HttpResponseFrame {
            status_code: 404,
            content_type: "application/json",
            body: r#"{"error":"route not found"}"#.to_string(),
        },
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    fn read_http_response<R: BufRead>(reader: &mut R) -> (String, String) {
        let mut header_block = String::new();
        let mut content_length: usize = 0;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0, "unexpected EOF reading HTTP response headers");
            header_block.push_str(&line);
            if line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    content_length = v.trim().parse::<usize>().unwrap();
                }
            }
        }
        let mut body = vec![0_u8; content_length];
        if content_length > 0 {
            reader.read_exact(&mut body).unwrap();
        }
        (header_block, String::from_utf8(body).unwrap())
    }

    #[test]
    fn chunked_request_decoding_succeeds_and_enforces_max_body_bytes_over_tcp() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = thread::spawn(move || {
            let (sock1, _) = listener.accept().unwrap();
            let req1 = read_http11_request(sock1, 64).unwrap();
            assert_eq!(req1.method, "POST");
            assert_eq!(req1.path, "/v1/tv/classify");
            assert_eq!(req1.body, b"{\"alert\":\"sqli-detected\"}");

            let (sock2, _) = listener.accept().unwrap();
            let err2 = read_http11_request(sock2, 10);
            assert!(matches!(err2, Err(CoreError::ResourceExhausted(_))));

            let (sock3, _) = listener.accept().unwrap();
            let err3 = read_http11_request(sock3, 64);
            assert!(matches!(err3, Err(CoreError::InvalidLayout(_))));
        });

        // 1. Valid multi-chunk request.
        {
            let mut client = TcpStream::connect(addr).unwrap();
            let raw = concat!(
                "POST /v1/tv/classify HTTP/1.1\r\n",
                "Host: localhost\r\n",
                "Transfer-Encoding: chunked\r\n",
                "\r\n",
                "A\r\n",
                "{\"alert\":\"\r\n",
                "F\r\n",
                "sqli-detected\"}\r\n",
                "0\r\n",
                "\r\n"
            );
            client.write_all(raw.as_bytes()).unwrap();
            client.flush().unwrap();
        }

        // 2. Oversized chunked request exceeding max_body_bytes = 10.
        {
            let mut client = TcpStream::connect(addr).unwrap();
            let raw = concat!(
                "POST /v1/tv/classify HTTP/1.1\r\n",
                "Host: localhost\r\n",
                "Transfer-Encoding: chunked\r\n",
                "\r\n",
                "6\r\n",
                "abcdef\r\n",
                "6\r\n",
                "ghijkl\r\n",
                "0\r\n",
                "\r\n"
            );
            client.write_all(raw.as_bytes()).unwrap();
            client.flush().unwrap();
        }

        // 3. Malformed hex chunk size.
        {
            let mut client = TcpStream::connect(addr).unwrap();
            let raw = concat!(
                "POST /v1/tv/classify HTTP/1.1\r\n",
                "Host: localhost\r\n",
                "Transfer-Encoding: chunked\r\n",
                "\r\n",
                "NOTHEX\r\n",
                "abc\r\n",
                "0\r\n",
                "\r\n"
            );
            client.write_all(raw.as_bytes()).unwrap();
            client.flush().unwrap();
        }

        server.join().unwrap();
    }

    #[test]
    fn keepalive_serves_two_sequential_requests_on_single_tcp_connection() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let cfg = HttpConnectionConfig {
            max_body_bytes: 1024,
            read_timeout: Some(Duration::from_secs(5)),
            write_timeout: Some(Duration::from_secs(5)),
            max_keepalive_requests: 4,
        };

        let server = thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            serve_http11_connection_keepalive(sock, &cfg, |req| {
                let payload = String::from_utf8_lossy(&req.body);
                HttpResponseFrame {
                    status_code: 200,
                    content_type: "application/json",
                    body: format!(r#"{{"path":"{}","echo":"{}"}}"#, req.path, payload),
                }
            })
            .unwrap()
        });

        let mut client = TcpStream::connect(addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut reader = BufReader::new(client.try_clone().unwrap());

        // First request with Connection: keep-alive.
        let req1 = concat!(
            "GET /healthz HTTP/1.1\r\n",
            "Host: localhost\r\n",
            "Connection: keep-alive\r\n",
            "\r\n"
        );
        client.write_all(req1.as_bytes()).unwrap();
        client.flush().unwrap();
        let (hdr1, body1) = read_http_response(&mut reader);
        assert!(hdr1.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(hdr1.contains("Connection: keep-alive\r\n"));
        assert_eq!(body1, r#"{"path":"/healthz","echo":""}"#);

        // Second request on the SAME TCP connection using chunked body and Connection: close.
        let req2 = concat!(
            "POST /v1/echo HTTP/1.1\r\n",
            "Host: localhost\r\n",
            "Transfer-Encoding: chunked\r\n",
            "Connection: close\r\n",
            "\r\n",
            "5\r\n",
            "hello\r\n",
            "0\r\n",
            "\r\n"
        );
        client.write_all(req2.as_bytes()).unwrap();
        client.flush().unwrap();
        let (hdr2, body2) = read_http_response(&mut reader);
        assert!(hdr2.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(hdr2.contains("Connection: close\r\n"));
        assert_eq!(body2, r#"{"path":"/v1/echo","echo":"hello"}"#);

        // Connection must now be cleanly closed (EOF).
        let mut eof_buf = [0_u8; 1];
        assert_eq!(reader.read(&mut eof_buf).unwrap(), 0);

        let served = server.join().unwrap();
        assert_eq!(served, 2);
    }
}
