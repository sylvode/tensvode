//! Live TCP/Thunderbolt-IP disaggregated Prefill-to-Decode (P/D) KV + Recurrent state wire
//! transport with SHA-256 payload authentication and transfer throughput telemetry (`P3-12`).

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::{Duration, Instant};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_manifest::sha2::sha256;

const PD_WIRE_MAGIC: [u8; 4] = *b"TVPD";
const PD_WIRE_VERSION: u32 = 1;
const PD_ACK_OK: [u8; 4] = *b"PDOK";
const MAX_PD_WIRE_BYTES: usize = 512 * 1024 * 1024;

/// Authenticated Prefill-to-Decode state transfer bundle carrying KV pages and optional
/// hybrid recurrent state (DeltaNet + Conv1d).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdWireStateBundle {
    pub request_id: u64,
    pub model_fingerprint: u64,
    pub layer_count: u32,
    pub seq_len: u32,
    pub kv_payload: Vec<u8>,
    pub recurrent_payload: Vec<u8>,
}

impl PdWireStateBundle {
    /// Computes the canonical SHA-256 commitment covering header metadata, KV bytes, and recurrent bytes.
    #[must_use]
    pub fn compute_sha256(&self) -> [u8; 32] {
        let mut preimage =
            Vec::with_capacity(32 + self.kv_payload.len() + self.recurrent_payload.len());
        preimage.extend_from_slice(&self.request_id.to_le_bytes());
        preimage.extend_from_slice(&self.model_fingerprint.to_le_bytes());
        preimage.extend_from_slice(&self.layer_count.to_le_bytes());
        preimage.extend_from_slice(&self.seq_len.to_le_bytes());
        preimage.extend_from_slice(&(self.kv_payload.len() as u64).to_le_bytes());
        preimage.extend_from_slice(&(self.recurrent_payload.len() as u64).to_le_bytes());
        preimage.extend_from_slice(&self.kv_payload);
        preimage.extend_from_slice(&self.recurrent_payload);
        sha256(&preimage)
    }
}

/// Telemetry emitted after one live TCP P/D handoff transfer.
#[derive(Clone, Copy, Debug)]
pub struct PdWireTransferReceipt {
    pub request_id: u64,
    pub total_payload_bytes: usize,
    pub elapsed_ms: f64,
    pub throughput_mb_s: f64,
    pub sha256_digest: [u8; 32],
}

/// TCP Decode-node listener receiving authenticated [`PdWireStateBundle`] handoffs.
pub struct PdTcpWireServer {
    listener: TcpListener,
    timeout: Duration,
}

impl PdTcpWireServer {
    pub fn bind(addr: &str, timeout: Duration) -> CoreResult<Self> {
        let listener = TcpListener::bind(addr)
            .map_err(|e| CoreError::IoError(format!("PdTcpWireServer bind failed: {e}")))?;
        Ok(Self { listener, timeout })
    }

    pub fn local_addr(&self) -> CoreResult<SocketAddr> {
        self.listener
            .local_addr()
            .map_err(|e| CoreError::IoError(format!("PdTcpWireServer local_addr failed: {e}")))
    }

    /// Accepts one Prefill client connection, validates the SHA-256 digest, and acknowledges.
    pub fn accept_one(&self) -> CoreResult<PdWireStateBundle> {
        let (mut stream, _) = self
            .listener
            .accept()
            .map_err(|e| CoreError::IoError(format!("PdTcpWireServer accept failed: {e}")))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));

        let mut hdr = [0_u8; 72];
        stream
            .read_exact(&mut hdr)
            .map_err(|e| CoreError::IoError(format!("PD wire header read failed: {e}")))?;
        if hdr[0..4] != PD_WIRE_MAGIC {
            return Err(CoreError::ArtifactCorrupted("PD wire magic mismatch"));
        }
        let ver = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        if ver != PD_WIRE_VERSION {
            return Err(CoreError::Unsupported(
                "unsupported PD wire protocol version",
            ));
        }
        let request_id = u64::from_le_bytes([
            hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
        ]);
        let model_fingerprint = u64::from_le_bytes([
            hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
        ]);
        let layer_count = u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
        let seq_len = u32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]);
        let kv_len = u32::from_le_bytes([hdr[32], hdr[33], hdr[34], hdr[35]]) as usize;
        let rec_len = u32::from_le_bytes([hdr[36], hdr[37], hdr[38], hdr[39]]) as usize;
        if kv_len.saturating_add(rec_len) > MAX_PD_WIRE_BYTES {
            return Err(CoreError::ResourceExhausted(
                "PD wire transfer exceeds 512 MiB cap",
            ));
        }
        let mut expected_sha = [0_u8; 32];
        expected_sha.copy_from_slice(&hdr[40..72]);

        let mut kv_payload = vec![0_u8; kv_len];
        let mut recurrent_payload = vec![0_u8; rec_len];
        if kv_len > 0 {
            stream
                .read_exact(&mut kv_payload)
                .map_err(|e| CoreError::IoError(format!("PD wire kv read failed: {e}")))?;
        }
        if rec_len > 0 {
            stream
                .read_exact(&mut recurrent_payload)
                .map_err(|e| CoreError::IoError(format!("PD wire recurrent read failed: {e}")))?;
        }

        let bundle = PdWireStateBundle {
            request_id,
            model_fingerprint,
            layer_count,
            seq_len,
            kv_payload,
            recurrent_payload,
        };
        if bundle.compute_sha256() != expected_sha {
            let _ = stream.write_all(b"PERR");
            return Err(CoreError::ArtifactCorrupted(
                "PD wire bundle SHA-256 integrity verification failed",
            ));
        }

        stream
            .write_all(&PD_ACK_OK)
            .map_err(|e| CoreError::IoError(format!("PD wire ack write failed: {e}")))?;
        stream
            .flush()
            .map_err(|e| CoreError::IoError(format!("PD wire ack flush failed: {e}")))?;
        Ok(bundle)
    }
}

/// TCP Prefill-node client pushing authenticated [`PdWireStateBundle`] handoffs to a Decode node.
pub struct PdTcpWireClient;

impl PdTcpWireClient {
    pub fn send_bundle(
        target: SocketAddr,
        bundle: &PdWireStateBundle,
        timeout: Duration,
    ) -> CoreResult<PdWireTransferReceipt> {
        let digest = bundle.compute_sha256();
        Self::send_bundle_with_digest(target, bundle, digest, timeout)
    }

    fn send_bundle_with_digest(
        target: SocketAddr,
        bundle: &PdWireStateBundle,
        digest: [u8; 32],
        timeout: Duration,
    ) -> CoreResult<PdWireTransferReceipt> {
        let t0 = Instant::now();
        let mut stream = TcpStream::connect_timeout(&target, timeout)
            .map_err(|e| CoreError::IoError(format!("PdTcpWireClient connect failed: {e}")))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));

        let kv_len = u32::try_from(bundle.kv_payload.len())
            .map_err(|_| CoreError::InvalidLayout("kv_payload exceeds u32::MAX"))?;
        let rec_len = u32::try_from(bundle.recurrent_payload.len())
            .map_err(|_| CoreError::InvalidLayout("recurrent_payload exceeds u32::MAX"))?;

        let mut hdr = Vec::with_capacity(72);
        hdr.extend_from_slice(&PD_WIRE_MAGIC);
        hdr.extend_from_slice(&PD_WIRE_VERSION.to_le_bytes());
        hdr.extend_from_slice(&bundle.request_id.to_le_bytes());
        hdr.extend_from_slice(&bundle.model_fingerprint.to_le_bytes());
        hdr.extend_from_slice(&bundle.layer_count.to_le_bytes());
        hdr.extend_from_slice(&bundle.seq_len.to_le_bytes());
        hdr.extend_from_slice(&kv_len.to_le_bytes());
        hdr.extend_from_slice(&rec_len.to_le_bytes());
        hdr.extend_from_slice(&digest);

        stream
            .write_all(&hdr)
            .map_err(|e| CoreError::IoError(format!("PD wire header write failed: {e}")))?;
        if !bundle.kv_payload.is_empty() {
            stream
                .write_all(&bundle.kv_payload)
                .map_err(|e| CoreError::IoError(format!("PD wire kv write failed: {e}")))?;
        }
        if !bundle.recurrent_payload.is_empty() {
            stream
                .write_all(&bundle.recurrent_payload)
                .map_err(|e| CoreError::IoError(format!("PD wire recurrent write failed: {e}")))?;
        }
        stream
            .flush()
            .map_err(|e| CoreError::IoError(format!("PD wire flush failed: {e}")))?;

        let mut ack = [0_u8; 4];
        stream
            .read_exact(&mut ack)
            .map_err(|e| CoreError::IoError(format!("PD wire ack read failed: {e}")))?;
        if ack != PD_ACK_OK {
            return Err(CoreError::ArtifactCorrupted(
                "Decode node rejected PD wire bundle (integrity/protocol failure)",
            ));
        }

        let elapsed_secs = t0.elapsed().as_secs_f64().max(1e-6);
        let total_bytes = bundle
            .kv_payload
            .len()
            .saturating_add(bundle.recurrent_payload.len());
        Ok(PdWireTransferReceipt {
            request_id: bundle.request_id,
            total_payload_bytes: total_bytes,
            elapsed_ms: elapsed_secs * 1000.0,
            throughput_mb_s: (total_bytes as f64 / (1024.0 * 1024.0)) / elapsed_secs,
            sha256_digest: digest,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn pd_tcp_wire_transfers_kv_and_deltanet_state_and_rejects_tampering() {
        let server = PdTcpWireServer::bind("127.0.0.1:0", Duration::from_secs(5)).unwrap();
        let addr = server.local_addr().unwrap();

        let bundle = PdWireStateBundle {
            request_id: 42,
            model_fingerprint: 0xDEAD_BEEF_CAFE_0001,
            layer_count: 40,
            seq_len: 512,
            kv_payload: (0..65_536).map(|i| (i % 251) as u8).collect(),
            recurrent_payload: (0..8_192).map(|i| ((i * 7) % 253) as u8).collect(),
        };

        let srv_handle = std::thread::spawn(move || {
            let ok_bundle = server.accept_one().unwrap();
            let bad_res = server.accept_one();
            (ok_bundle, bad_res)
        });

        // 1) Valid authenticated handoff succeeds bit-for-bit.
        let receipt = PdTcpWireClient::send_bundle(addr, &bundle, Duration::from_secs(5)).unwrap();
        assert_eq!(receipt.total_payload_bytes, 65_536 + 8_192);
        assert!(receipt.throughput_mb_s > 0.0);

        // 2) Tampered digest is rejected by Decode server.
        let mut bad_digest = bundle.compute_sha256();
        bad_digest[0] ^= 0xFF;
        let bad_client = PdTcpWireClient::send_bundle_with_digest(
            addr,
            &bundle,
            bad_digest,
            Duration::from_secs(5),
        );
        assert!(matches!(bad_client, Err(CoreError::ArtifactCorrupted(_))));

        let (received, srv_bad) = srv_handle.join().unwrap();
        assert_eq!(received, bundle);
        assert!(matches!(srv_bad, Err(CoreError::ArtifactCorrupted(_))));
    }

    #[test]
    #[ignore = "live two-host Apple Silicon / cluster P/D KV+DeltaNet TCP handoff benchmark"]
    fn live_cross_host_pd_wire_bench() {
        let role = std::env::var("TV_PD_ROLE").unwrap();
        let addr = std::env::var("TV_PD_ADDR").unwrap();
        let kv_mb: usize = std::env::var("TV_PD_KV_MB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);
        let rec_mb: usize = std::env::var("TV_PD_REC_MB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4);
        let iters: usize = std::env::var("TV_PD_ITERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(3);

        if role == "server" {
            let server = PdTcpWireServer::bind(&addr, Duration::from_secs(30)).unwrap();
            println!("PD_WIRE_SERVER_READY addr={}", server.local_addr().unwrap());
            for i in 0..iters {
                let b = server.accept_one().unwrap();
                println!(
                    "PD_WIRE_SERVER_RX iter={i} req={} kv_bytes={} rec_bytes={} sha256_ok=true",
                    b.request_id,
                    b.kv_payload.len(),
                    b.recurrent_payload.len()
                );
            }
        } else {
            let kv_bytes = kv_mb * 1024 * 1024;
            let rec_bytes = rec_mb * 1024 * 1024;
            let bundle = PdWireStateBundle {
                request_id: 1001,
                model_fingerprint: 0x5456_5134_3335_4201,
                layer_count: 40,
                seq_len: 2048,
                kv_payload: (0..kv_bytes).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect(),
                recurrent_payload: (0..rec_bytes)
                    .map(|i| ((i * 17 + 3) & 0xFF) as u8)
                    .collect(),
            };
            let target: SocketAddr = addr.parse().unwrap();
            let mut total_ms = 0.0_f64;
            for i in 0..iters {
                let r =
                    PdTcpWireClient::send_bundle(target, &bundle, Duration::from_secs(30)).unwrap();
                total_ms += r.elapsed_ms;
                println!(
                    "PD_WIRE_CLIENT_TX iter={i} bytes={} elapsed_ms={:.2} throughput_mb_s={:.2} sha256_ok=true",
                    r.total_payload_bytes, r.elapsed_ms, r.throughput_mb_s
                );
            }
            let avg_ms = total_ms / iters as f64;
            let total_mb = (kv_bytes + rec_bytes) as f64 / (1024.0 * 1024.0);
            println!(
                "PD_WIRE_LIVE_SUMMARY total_mb={total_mb:.1} iters={iters} avg_ms={avg_ms:.2} avg_mb_s={:.2}",
                total_mb / (avg_ms / 1000.0)
            );
        }
    }
}
