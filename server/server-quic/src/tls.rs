//! TLS 1.3 certificate management, Ed25519 self-signed loopback generation (`<= 14 days`),
//! `--access lan` strict PEM + `0600` private key mode verification (`83 TlsConfigInvalid`),
//! X.509 SPKI / DER SHA-256 fingerprinting, and `quinn` Server/Client config builders.

use std::fs;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use rcgen::{CertificateParams, KeyPair, PKCS_ED25519};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::ring;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName, UnixTime};
use rustls::{DigitallySignedStruct, Error as TlsError, SignatureScheme};
use sha2::{Digest, Sha256};
use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};
use tensvode_server_core::MAX_SELF_SIGNED_CERT_DAYS;

/// Native QUIC ALPN protocol identifier for `tv-rt/v1`.
pub const ALPN_TV_RT_V1: &[u8] = b"tv-rt/1";

/// HTTP/3 WebTransport ALPN protocol identifier.
pub const ALPN_HTTP3: &[u8] = b"h3";

/// Loaded or generated TLS 1.3 certificate material and cryptographic pins exposed in `/health`.
#[derive(Clone, Debug)]
pub struct QuicTlsMaterial {
    pub cert_chain: Vec<CertificateDer<'static>>,
    pub private_key_der: Vec<u8>,
    pub private_key_is_pkcs8: bool,
    pub cert_der_sha256: String,
    pub cert_spki_sha256: String,
    pub is_self_signed: bool,
}

impl QuicTlsMaterial {
    fn private_key(&self) -> CoreResult<PrivateKeyDer<'static>> {
        if self.private_key_is_pkcs8 {
            Ok(PrivateKeyDer::Pkcs8(self.private_key_der.clone().into()))
        } else {
            let mut reader = BufReader::new(self.private_key_der.as_slice());
            rustls_pemfile::private_key(&mut reader)
                .map_err(|e| {
                    CoreError::realtime(
                        RealtimeErrorCode::TlsConfigInvalid,
                        "tls",
                        format!("failed to parse PEM private key: {e}"),
                    )
                })?
                .ok_or_else(|| {
                    CoreError::realtime(
                        RealtimeErrorCode::TlsConfigInvalid,
                        "tls",
                        "no private key found in PEM file",
                    )
                })
        }
    }
}

/// Generates an in-memory Ed25519 self-signed certificate valid for `<= 14 days` (13 days)
/// with SANs `localhost`, `127.0.0.1`, `::1`, compatible with WebTransport `serverCertificateHashes`.
pub fn generate_ephemeral_loopback_ed25519_cert() -> CoreResult<QuicTlsMaterial> {
    let key_pair = KeyPair::generate_for(&PKCS_ED25519).map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::TlsConfigInvalid,
            "tls-self-signed",
            format!("Ed25519 key generation failed: {e}"),
        )
    })?;
    let mut params = CertificateParams::new(vec![
        "localhost".to_string(),
        "127.0.0.1".to_string(),
        "::1".to_string(),
    ])
    .map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::TlsConfigInvalid,
            "tls-self-signed",
            format!("certificate SAN params failed: {e}"),
        )
    })?;
    let now = time::OffsetDateTime::from(SystemTime::now());
    let valid_days = i64::from(MAX_SELF_SIGNED_CERT_DAYS.saturating_sub(1).max(1));
    params.not_before = now - time::Duration::minutes(5);
    params.not_after = now + time::Duration::days(valid_days);

    let cert = params.self_signed(&key_pair).map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::TlsConfigInvalid,
            "tls-self-signed",
            format!("Ed25519 self-signing failed: {e}"),
        )
    })?;
    let cert_der = cert.der().clone();
    let cert_der_sha256 = sha256_hex(cert_der.as_ref());
    let spki_bytes = extract_spki_from_x509_der(cert_der.as_ref())
        .unwrap_or_else(|| build_ed25519_spki_der(key_pair.public_key_raw()));
    let cert_spki_sha256 = sha256_hex(&spki_bytes);

    Ok(QuicTlsMaterial {
        cert_chain: vec![cert_der],
        private_key_der: key_pair.serialize_der(),
        private_key_is_pkcs8: true,
        cert_der_sha256,
        cert_spki_sha256,
        is_self_signed: true,
    })
}

/// Loads TLS 1.3 cert chain & private key from PEM files, enforcing Unix `0600` permission
/// check (`(mode & 0o077) == 0`) on the private key file (error `83 TlsConfigInvalid`).
pub fn load_tls_from_pem_files(
    cert_path: &Path,
    key_path: &Path,
    enforce_0600: bool,
) -> CoreResult<QuicTlsMaterial> {
    if !cert_path.is_file() {
        return Err(CoreError::realtime(
            RealtimeErrorCode::TlsConfigInvalid,
            "tls-pem",
            format!("--tls-cert path does not exist: {}", cert_path.display()),
        ));
    }
    if !key_path.is_file() {
        return Err(CoreError::realtime(
            RealtimeErrorCode::TlsConfigInvalid,
            "tls-pem",
            format!("--tls-key path does not exist: {}", key_path.display()),
        ));
    }
    #[cfg(unix)]
    if enforce_0600 {
        use std::os::unix::fs::PermissionsExt;
        let meta = fs::metadata(key_path).map_err(|e| {
            CoreError::realtime(
                RealtimeErrorCode::TlsConfigInvalid,
                "tls-pem",
                format!("cannot stat --tls-key {}: {e}", key_path.display()),
            )
        })?;
        let mode = meta.permissions().mode() & 0o777;
        if (mode & 0o077) != 0 {
            return Err(CoreError::realtime(
                RealtimeErrorCode::TlsConfigInvalid,
                "tls-pem",
                format!(
                    "--tls-key {} has insecure permissions {:04o}; required 0600 (no group/world access)",
                    key_path.display(),
                    mode
                ),
            ));
        }
    }

    let cert_bytes = fs::read(cert_path).map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::TlsConfigInvalid,
            "tls-pem",
            format!("failed to read --tls-cert: {e}"),
        )
    })?;
    let mut cert_reader = BufReader::new(cert_bytes.as_slice());
    let cert_chain: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut cert_reader)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| {
            CoreError::realtime(
                RealtimeErrorCode::TlsConfigInvalid,
                "tls-pem",
                format!("invalid PEM certificate: {e}"),
            )
        })?;
    if cert_chain.is_empty() {
        return Err(CoreError::realtime(
            RealtimeErrorCode::TlsConfigInvalid,
            "tls-pem",
            "PEM certificate file contains zero certificates",
        ));
    }

    let key_pem = fs::read(key_path).map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::TlsConfigInvalid,
            "tls-pem",
            format!("failed to read --tls-key: {e}"),
        )
    })?;
    // Validate private key parses cleanly immediately.
    let mut key_reader = BufReader::new(key_pem.as_slice());
    let _parsed_key = rustls_pemfile::private_key(&mut key_reader)
        .map_err(|e| {
            CoreError::realtime(
                RealtimeErrorCode::TlsConfigInvalid,
                "tls-pem",
                format!("invalid PEM private key: {e}"),
            )
        })?
        .ok_or_else(|| {
            CoreError::realtime(
                RealtimeErrorCode::TlsConfigInvalid,
                "tls-pem",
                "PEM private key file contains zero keys",
            )
        })?;

    let leaf_der = cert_chain[0].as_ref();
    let cert_der_sha256 = sha256_hex(leaf_der);
    let spki = extract_spki_from_x509_der(leaf_der).unwrap_or_else(|| leaf_der.to_vec());
    let cert_spki_sha256 = sha256_hex(&spki);

    Ok(QuicTlsMaterial {
        cert_chain,
        private_key_der: key_pem,
        private_key_is_pkcs8: false,
        cert_der_sha256,
        cert_spki_sha256,
        is_self_signed: false,
    })
}

/// Resolves TLS material per `--access local|lan` security policy (Spec §2.3 & RT21):
/// - `--access lan`: MUST provide explicit `--tls-cert` + `--tls-key` (`0600`), else error `83`.
/// - `--access local`: uses explicit PEM if given, else auto-generates in-memory Ed25519 cert.
pub fn resolve_server_tls(
    access_is_lan: bool,
    tls_cert: Option<&Path>,
    tls_key: Option<&Path>,
) -> CoreResult<QuicTlsMaterial> {
    match (tls_cert, tls_key) {
        (Some(c), Some(k)) => load_tls_from_pem_files(c, k, true),
        (Some(_), None) | (None, Some(_)) => Err(CoreError::realtime(
            RealtimeErrorCode::TlsConfigInvalid,
            "tls",
            "both --tls-cert and --tls-key must be specified together",
        )),
        (None, None) => {
            if access_is_lan {
                return Err(CoreError::realtime(
                    RealtimeErrorCode::TlsConfigInvalid,
                    "tls-lan",
                    "--access lan with QUIC/WebTransport requires explicit --tls-cert and --tls-key (0600)",
                ));
            }
            generate_ephemeral_loopback_ed25519_cert()
        }
    }
}

/// Builds a `quinn::ServerConfig` with TLS 1.3, 0-RTT early data, RFC 9221 Datagrams,
/// `initial_mtu(1200)`, and ALPN negotiation (`tv-rt/1`, optional `h3`).
pub fn build_quinn_server_config(
    tls: &QuicTlsMaterial,
    enable_webtransport: bool,
) -> CoreResult<quinn::ServerConfig> {
    #[allow(deprecated)]
    let provider = Arc::new(ring::default_provider());
    let mut rustls_cfg = rustls::ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| {
            CoreError::realtime(
                RealtimeErrorCode::TlsConfigInvalid,
                "quinn-server-tls",
                format!("TLS 1.3 builder failed: {e}"),
            )
        })?
        .with_no_client_auth()
        .with_single_cert(tls.cert_chain.clone(), tls.private_key()?)
        .map_err(|e| {
            CoreError::realtime(
                RealtimeErrorCode::TlsConfigInvalid,
                "quinn-server-tls",
                format!("server cert/key mismatch: {e}"),
            )
        })?;

    let mut alpns = vec![ALPN_TV_RT_V1.to_vec()];
    if enable_webtransport {
        alpns.push(ALPN_HTTP3.to_vec());
    }
    rustls_cfg.alpn_protocols = alpns;
    // Enable TLS 1.3 0-RTT early data for fast reconnects (RT14).
    rustls_cfg.max_early_data_size = u32::MAX;

    let quic_crypto = QuicServerConfig::try_from(rustls_cfg).map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::TlsConfigInvalid,
            "quinn-server-tls",
            format!("QuicServerConfig conversion failed: {e}"),
        )
    })?;

    let mut server_cfg = quinn::ServerConfig::with_crypto(Arc::new(quic_crypto));
    let mut transport = quinn::TransportConfig::default();
    transport.initial_mtu(1200);
    transport.datagram_receive_buffer_size(Some(256 * 1024));
    transport.datagram_send_buffer_size(256 * 1024);
    transport.keep_alive_interval(Some(Duration::from_secs(5)));
    if let Ok(idle) = Duration::from_secs(30).try_into() {
        transport.max_idle_timeout(Some(idle));
    }
    server_cfg.transport_config(Arc::new(transport));
    Ok(server_cfg)
}

/// Builds a `quinn::ClientConfig` pinned strictly to `expected_cert_der_sha256`
/// (equivalent to WebTransport `serverCertificateHashes` SHA-256 verification) with 0-RTT enabled.
pub fn build_pinned_client_config(
    expected_cert_der_sha256: &str,
    alpn: &[u8],
) -> CoreResult<quinn::ClientConfig> {
    #[allow(deprecated)]
    let provider = Arc::new(ring::default_provider());
    let verifier = Arc::new(PinnedCertSha256Verifier {
        expected_sha256_hex: expected_cert_der_sha256.to_ascii_lowercase(),
        algs: provider.signature_verification_algorithms,
    });
    let mut rustls_cfg = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| {
            CoreError::realtime(
                RealtimeErrorCode::HandshakeFailed,
                "quinn-client-tls",
                format!("TLS 1.3 client builder failed: {e}"),
            )
        })?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_no_client_auth();
    rustls_cfg.alpn_protocols = vec![alpn.to_vec()];
    rustls_cfg.enable_early_data = true;

    let quic_crypto = QuicClientConfig::try_from(rustls_cfg).map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "quinn-client-tls",
            format!("QuicClientConfig conversion failed: {e}"),
        )
    })?;
    let mut client_cfg = quinn::ClientConfig::new(Arc::new(quic_crypto));
    let mut transport = quinn::TransportConfig::default();
    transport.initial_mtu(1200);
    transport.datagram_receive_buffer_size(Some(256 * 1024));
    transport.datagram_send_buffer_size(256 * 1024);
    transport.keep_alive_interval(Some(Duration::from_secs(5)));
    if let Ok(idle) = Duration::from_secs(30).try_into() {
        transport.max_idle_timeout(Some(idle));
    }
    client_cfg.transport_config(Arc::new(transport));
    Ok(client_cfg)
}

#[derive(Debug)]
struct PinnedCertSha256Verifier {
    expected_sha256_hex: String,
    algs: rustls::crypto::WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for PinnedCertSha256Verifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, TlsError> {
        let actual = sha256_hex(end_entity.as_ref());
        if actual == self.expected_sha256_hex {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(TlsError::InvalidCertificate(
                rustls::CertificateError::BadSignature,
            ))
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        rustls::crypto::verify_tls12_signature(message, cert, dss, &self.algs)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.algs)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algs.supported_schemes()
    }
}

fn build_ed25519_spki_der(raw_pubkey: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + raw_pubkey.len());
    out.extend_from_slice(&[
        0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00,
    ]);
    out.extend_from_slice(raw_pubkey);
    out
}

/// Extracts the SubjectPublicKeyInfo ASN.1 DER element from an X.509 certificate DER byte slice.
fn extract_spki_from_x509_der(cert_der: &[u8]) -> Option<Vec<u8>> {
    let (_, cert_body, _) = read_der_tlv(cert_der)?;
    let (_, tbs_body, _) = read_der_tlv(cert_body)?;
    let mut cursor = tbs_body;
    // Optional explicit [0] version tag (0xA0)
    if cursor.first() == Some(&0xA0) {
        let (_, _, rest) = read_der_tlv(cursor)?;
        cursor = rest;
    }
    // Skip serialNumber, signature, issuer, validity, subject (5 TLV elements)
    for _ in 0..5 {
        let (_, _, rest) = read_der_tlv(cursor)?;
        cursor = rest;
    }
    let (spki_total, _, _) = read_der_tlv(cursor)?;
    Some(spki_total.to_vec())
}

fn read_der_tlv(input: &[u8]) -> Option<(&[u8], &[u8], &[u8])> {
    if input.len() < 2 {
        return None;
    }
    let len_byte = input[1];
    let (hdr_len, body_len) = if (len_byte & 0x80) == 0 {
        (2_usize, usize::from(len_byte))
    } else {
        let n_octets = usize::from(len_byte & 0x7F);
        if n_octets == 0 || n_octets > 4 || input.len() < 2 + n_octets {
            return None;
        }
        let mut len = 0_usize;
        for &b in &input[2..2 + n_octets] {
            len = (len << 8) | usize::from(b);
        }
        (2 + n_octets, len)
    };
    let total = hdr_len.checked_add(body_len)?;
    if total > input.len() {
        return None;
    }
    Some((&input[..total], &input[hdr_len..total], &input[total..]))
}

pub(crate) fn sha256_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}
