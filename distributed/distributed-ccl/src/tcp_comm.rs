//! Cross-node TCP collective communicator implementing `CollectiveCommunicator`
//! over standard library `std::net` sockets with binary length-prefixed framing
//! and bounded read/write timeouts.

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distributed_core::CollectiveCommunicator;

const HEADER_LEN: usize = 8;
const MAX_FRAME_BYTES: usize = 512 * 1024 * 1024;
const HANDSHAKE_REQ_MAGIC: [u8; 4] = *b"TVCL";
const HANDSHAKE_ACK_MAGIC: [u8; 4] = *b"TVOK";

const OP_HANDSHAKE_REQ: u8 = 1;
const OP_HANDSHAKE_ACK: u8 = 2;
const OP_ALL_REDUCE_SUM_F32: u8 = 10;
const OP_ALL_REDUCE_SUM_F64: u8 = 11;
const OP_ALL_REDUCE_MIN_U32: u8 = 12;
const OP_ALL_GATHER_F32: u8 = 13;
const OP_REDUCE_SCATTER_SUM_F32: u8 = 14;
const OP_ERROR: u8 = 255;

enum TcpTransport {
    SingleRank,
    Coordinator {
        /// Streams for ranks `1..world_size`, indexed by `peer_rank - 1`.
        peers: Vec<TcpStream>,
    },
    Worker {
        coordinator: TcpStream,
    },
}

/// Multi-host TCP collective communicator using a rank-0 coordinator star topology
/// with length-prefixed binary framing and per-socket read/write timeouts.
pub struct TcpRankComm {
    rank: usize,
    world_size: usize,
    timeout: Duration,
    transport: Mutex<TcpTransport>,
}

impl TcpRankComm {
    /// Returns the configured socket I/O timeout for this communicator.
    #[must_use]
    pub const fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Creates a connected world of `world_size` communicators over loopback TCP (`127.0.0.1:0`).
    ///
    /// Intended for local multi-rank integration testing and loopback benchmarking.
    pub fn new_world_loopback(world_size: usize, timeout: Duration) -> CoreResult<Vec<Self>> {
        if world_size == 0 {
            return Err(CoreError::Config("world_size must be >= 1"));
        }
        if timeout.is_zero() {
            return Err(CoreError::Config("timeout must be > 0"));
        }
        if world_size == 1 {
            return Ok(vec![Self {
                rank: 0,
                world_size: 1,
                timeout,
                transport: Mutex::new(TcpTransport::SingleRank),
            }]);
        }

        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|e| CoreError::IoError(format!("failed to bind loopback listener: {e}")))?;
        let coordinator_addr = listener
            .local_addr()
            .map_err(|e| CoreError::IoError(format!("failed to query listener address: {e}")))?;

        let mut results: Vec<CoreResult<Self>> = Vec::with_capacity(world_size);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(world_size);
            let mut listener_opt = Some(listener);
            for r in 0..world_size {
                let rank_listener = if r == 0 { listener_opt.take() } else { None };
                handles.push(scope.spawn(move || {
                    Self::from_endpoints(r, world_size, coordinator_addr, rank_listener, timeout)
                }));
            }
            for handle in handles {
                match handle.join() {
                    Ok(res) => results.push(res),
                    Err(_) => results.push(Err(CoreError::Cancelled(
                        "loopback communicator setup thread panicked",
                    ))),
                }
            }
        });

        let mut comms = Vec::with_capacity(world_size);
        for res in results {
            comms.push(res?);
        }
        Ok(comms)
    }

    /// Connects a rank into a multi-host TCP collective world coordinated by rank 0.
    ///
    /// Rank 0 accepts `world_size - 1` peer connections on `listener_if_rank0` (or binds
    /// `coordinator_addr` if `listener_if_rank0` is `None`). Non-zero ranks connect to
    /// `coordinator_addr` and complete a rank-identifying handshake.
    pub fn from_endpoints(
        rank: usize,
        world_size: usize,
        coordinator_addr: SocketAddr,
        listener_if_rank0: Option<TcpListener>,
        timeout: Duration,
    ) -> CoreResult<Self> {
        if world_size == 0 {
            return Err(CoreError::Config("world_size must be >= 1"));
        }
        if rank >= world_size {
            return Err(CoreError::Config("rank must be < world_size"));
        }
        if timeout.is_zero() {
            return Err(CoreError::Config("timeout must be > 0"));
        }
        if world_size == 1 {
            return Ok(Self {
                rank: 0,
                world_size: 1,
                timeout,
                transport: Mutex::new(TcpTransport::SingleRank),
            });
        }

        let transport = if rank == 0 {
            let listener = match listener_if_rank0 {
                Some(l) => l,
                None => TcpListener::bind(coordinator_addr).map_err(|e| {
                    CoreError::IoError(format!(
                        "rank 0 failed to bind coordinator {coordinator_addr}: {e}"
                    ))
                })?,
            };
            accept_world_peers(listener, world_size, timeout)?
        } else {
            connect_to_coordinator(rank, world_size, coordinator_addr, timeout)?
        };

        Ok(Self {
            rank,
            world_size,
            timeout,
            transport: Mutex::new(transport),
        })
    }
}

fn configure_stream(stream: &TcpStream, timeout: Duration) -> CoreResult<()> {
    stream
        .set_nonblocking(false)
        .map_err(|e| CoreError::IoError(format!("failed to set blocking mode: {e}")))?;
    stream
        .set_nodelay(true)
        .map_err(|e| CoreError::IoError(format!("failed to enable TCP_NODELAY: {e}")))?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|e| CoreError::IoError(format!("failed to set read timeout: {e}")))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|e| CoreError::IoError(format!("failed to set write timeout: {e}")))?;
    Ok(())
}

fn accept_world_peers(
    listener: TcpListener,
    world_size: usize,
    timeout: Duration,
) -> CoreResult<TcpTransport> {
    listener
        .set_nonblocking(true)
        .map_err(|e| CoreError::IoError(format!("failed to set listener nonblocking: {e}")))?;

    let expected_peers = world_size - 1;
    let mut slots: Vec<Option<TcpStream>> = (0..expected_peers).map(|_| None).collect();
    let mut connected = 0usize;
    let deadline = Instant::now() + timeout;

    while connected < expected_peers {
        match listener.accept() {
            Ok((mut stream, _peer_addr)) => {
                configure_stream(&stream, timeout)?;
                let (op, payload) = recv_frame(&mut stream)?;
                if op != OP_HANDSHAKE_REQ || payload.len() != 12 {
                    return Err(CoreError::IoError(format!(
                        "invalid handshake frame from peer: op={op}, len={}",
                        payload.len()
                    )));
                }
                if payload[0..4] != HANDSHAKE_REQ_MAGIC {
                    return Err(CoreError::IoError("invalid handshake magic".to_string()));
                }
                let peer_rank =
                    u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
                let peer_world =
                    u32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]) as usize;

                if peer_world != world_size {
                    return Err(CoreError::Config(
                        "peer world_size does not match coordinator world_size",
                    ));
                }
                if peer_rank == 0 || peer_rank >= world_size {
                    return Err(CoreError::Config(
                        "peer rank out of valid range 1..world_size",
                    ));
                }
                let slot_idx = peer_rank - 1;
                if slots[slot_idx].is_some() {
                    return Err(CoreError::Config("duplicate peer rank during handshake"));
                }

                send_frame(&mut stream, OP_HANDSHAKE_ACK, &HANDSHAKE_ACK_MAGIC)?;
                slots[slot_idx] = Some(stream);
                connected += 1;
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    return Err(CoreError::IoError(format!(
                        "timed out waiting for peer connections ({connected}/{expected_peers} connected)"
                    )));
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(e) => {
                return Err(CoreError::IoError(format!(
                    "coordinator accept failed: {e}"
                )));
            }
        }
    }

    let mut peers = Vec::with_capacity(expected_peers);
    for slot in slots {
        let stream = slot.ok_or_else(|| {
            CoreError::IoError("missing peer stream after handshake completion".to_string())
        })?;
        peers.push(stream);
    }

    Ok(TcpTransport::Coordinator { peers })
}

fn connect_to_coordinator(
    rank: usize,
    world_size: usize,
    coordinator_addr: SocketAddr,
    timeout: Duration,
) -> CoreResult<TcpTransport> {
    let deadline = Instant::now() + timeout;
    let mut stream = loop {
        let now = Instant::now();
        if now >= deadline {
            return Err(CoreError::IoError(format!(
                "rank {rank} timed out connecting to coordinator {coordinator_addr}"
            )));
        }
        let remaining = deadline.saturating_duration_since(now);
        match TcpStream::connect_timeout(&coordinator_addr, remaining) {
            Ok(s) => break s,
            Err(e) if e.kind() == ErrorKind::ConnectionRefused => {
                if Instant::now() >= deadline {
                    return Err(CoreError::IoError(format!(
                        "rank {rank} connection refused by coordinator {coordinator_addr}: {e}"
                    )));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                return Err(CoreError::IoError(format!(
                    "rank {rank} failed to connect to coordinator {coordinator_addr}: {e}"
                )));
            }
        }
    };

    configure_stream(&stream, timeout)?;

    let rank_u32 = u32::try_from(rank).map_err(|_| CoreError::Config("rank exceeds u32::MAX"))?;
    let world_u32 =
        u32::try_from(world_size).map_err(|_| CoreError::Config("world_size exceeds u32::MAX"))?;

    let mut req = [0u8; 12];
    req[0..4].copy_from_slice(&HANDSHAKE_REQ_MAGIC);
    req[4..8].copy_from_slice(&rank_u32.to_le_bytes());
    req[8..12].copy_from_slice(&world_u32.to_le_bytes());

    send_frame(&mut stream, OP_HANDSHAKE_REQ, &req)?;

    let (op, ack) = recv_frame(&mut stream)?;
    if op != OP_HANDSHAKE_ACK || ack.as_slice() != HANDSHAKE_ACK_MAGIC {
        return Err(CoreError::IoError(format!(
            "rank {rank} received invalid handshake ack: op={op}, len={}",
            ack.len()
        )));
    }

    Ok(TcpTransport::Worker {
        coordinator: stream,
    })
}

fn send_frame(stream: &mut TcpStream, op: u8, payload: &[u8]) -> CoreResult<()> {
    let payload_len = u32::try_from(payload.len())
        .map_err(|_| CoreError::InvalidLayout("TCP collective frame exceeds u32 length limit"))?;
    if payload.len() > MAX_FRAME_BYTES {
        return Err(CoreError::InvalidLayout(
            "TCP collective frame exceeds maximum allowed byte size",
        ));
    }

    let mut header = [0u8; HEADER_LEN];
    header[0] = op;
    header[4..8].copy_from_slice(&payload_len.to_le_bytes());

    stream
        .write_all(&header)
        .map_err(|e| CoreError::IoError(format!("TCP frame header write failed: {e}")))?;
    if !payload.is_empty() {
        stream
            .write_all(payload)
            .map_err(|e| CoreError::IoError(format!("TCP frame payload write failed: {e}")))?;
    }
    Ok(())
}

fn recv_frame(stream: &mut TcpStream) -> CoreResult<(u8, Vec<u8>)> {
    let mut header = [0u8; HEADER_LEN];
    stream
        .read_exact(&mut header)
        .map_err(|e| CoreError::IoError(format!("TCP frame header read failed: {e}")))?;

    let op = header[0];
    let payload_len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
    if payload_len > MAX_FRAME_BYTES {
        return Err(CoreError::IoError(format!(
            "TCP frame payload length {payload_len} exceeds limit {MAX_FRAME_BYTES}"
        )));
    }

    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        stream
            .read_exact(&mut payload)
            .map_err(|e| CoreError::IoError(format!("TCP frame payload read failed: {e}")))?;
    }
    Ok((op, payload))
}

fn recv_expected_frame(stream: &mut TcpStream, expected_op: u8) -> CoreResult<Vec<u8>> {
    let (op, payload) = recv_frame(stream)?;
    if op == OP_ERROR {
        return Err(CoreError::InvalidLayout(
            "collective mismatch reported by coordinator",
        ));
    }
    if op != expected_op {
        return Err(CoreError::IoError(format!(
            "unexpected collective op tag: expected {expected_op}, got {op}"
        )));
    }
    Ok(payload)
}

fn broadcast_error(peers: &mut [TcpStream], msg: &[u8]) {
    for peer in peers.iter_mut() {
        let _ = send_frame(peer, OP_ERROR, msg);
    }
}

fn encode_f32_slice(data: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn decode_f32_slice(bytes: &[u8]) -> CoreResult<Vec<f32>> {
    if bytes.len() % 4 != 0 {
        return Err(CoreError::IoError(format!(
            "f32 payload byte length {} is not a multiple of 4",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn accumulate_f32_bytes(acc: &mut [f32], bytes: &[u8]) -> CoreResult<()> {
    if bytes.len() != acc.len() * 4 {
        return Err(CoreError::InvalidLayout(
            "f32 collective payload length mismatch across ranks",
        ));
    }
    for (dst, chunk) in acc.iter_mut().zip(bytes.chunks_exact(4)) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        // Deliberate IEEE-754 FP32 addition so `3e38_f32 + 3e38_f32 -> +Inf` matches hardware FP32 AllReduce.
        *dst += v;
    }
    Ok(())
}

fn encode_f64_slice(data: &[f64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(data.len() * 8);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn decode_f64_slice(bytes: &[u8]) -> CoreResult<Vec<f64>> {
    if bytes.len() % 8 != 0 {
        return Err(CoreError::IoError(format!(
            "f64 payload byte length {} is not a multiple of 8",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 8);
    for chunk in bytes.chunks_exact(8) {
        out.push(f64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]));
    }
    Ok(out)
}

fn accumulate_f64_bytes(acc: &mut [f64], bytes: &[u8]) -> CoreResult<()> {
    if bytes.len() != acc.len() * 8 {
        return Err(CoreError::InvalidLayout(
            "f64 collective payload length mismatch across ranks",
        ));
    }
    for (dst, chunk) in acc.iter_mut().zip(bytes.chunks_exact(8)) {
        let v = f64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        *dst += v;
    }
    Ok(())
}

impl CollectiveCommunicator for TcpRankComm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn all_reduce_sum_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        let mut guard = self
            .transport
            .lock()
            .map_err(|_| CoreError::Cancelled("TCP communicator mutex poisoned"))?;

        match &mut *guard {
            TcpTransport::SingleRank => Ok(local.to_vec()),
            TcpTransport::Coordinator { peers } => {
                let expected_bytes = local.len() * 4;
                let mut acc = local.to_vec();
                for peer in peers.iter_mut() {
                    let payload = recv_expected_frame(peer, OP_ALL_REDUCE_SUM_F32)?;
                    if payload.len() != expected_bytes {
                        broadcast_error(peers, b"all_reduce_sum_f32 length mismatch");
                        return Err(CoreError::InvalidLayout(
                            "all_reduce_sum_f32 length mismatch across ranks",
                        ));
                    }
                    accumulate_f32_bytes(&mut acc, &payload)?;
                }
                let out_bytes = encode_f32_slice(&acc);
                for peer in peers.iter_mut() {
                    send_frame(peer, OP_ALL_REDUCE_SUM_F32, &out_bytes)?;
                }
                Ok(acc)
            }
            TcpTransport::Worker { coordinator } => {
                let req_bytes = encode_f32_slice(local);
                send_frame(coordinator, OP_ALL_REDUCE_SUM_F32, &req_bytes)?;
                let resp = recv_expected_frame(coordinator, OP_ALL_REDUCE_SUM_F32)?;
                if resp.len() != local.len() * 4 {
                    return Err(CoreError::InvalidLayout(
                        "all_reduce_sum_f32 response length mismatch",
                    ));
                }
                decode_f32_slice(&resp)
            }
        }
    }

    fn all_reduce_sum_f64(&self, local: &[f64]) -> CoreResult<Vec<f64>> {
        let mut guard = self
            .transport
            .lock()
            .map_err(|_| CoreError::Cancelled("TCP communicator mutex poisoned"))?;

        match &mut *guard {
            TcpTransport::SingleRank => Ok(local.to_vec()),
            TcpTransport::Coordinator { peers } => {
                let expected_bytes = local.len() * 8;
                let mut acc = local.to_vec();
                for peer in peers.iter_mut() {
                    let payload = recv_expected_frame(peer, OP_ALL_REDUCE_SUM_F64)?;
                    if payload.len() != expected_bytes {
                        broadcast_error(peers, b"all_reduce_sum_f64 length mismatch");
                        return Err(CoreError::InvalidLayout(
                            "all_reduce_sum_f64 length mismatch across ranks",
                        ));
                    }
                    accumulate_f64_bytes(&mut acc, &payload)?;
                }
                let out_bytes = encode_f64_slice(&acc);
                for peer in peers.iter_mut() {
                    send_frame(peer, OP_ALL_REDUCE_SUM_F64, &out_bytes)?;
                }
                Ok(acc)
            }
            TcpTransport::Worker { coordinator } => {
                let req_bytes = encode_f64_slice(local);
                send_frame(coordinator, OP_ALL_REDUCE_SUM_F64, &req_bytes)?;
                let resp = recv_expected_frame(coordinator, OP_ALL_REDUCE_SUM_F64)?;
                if resp.len() != local.len() * 8 {
                    return Err(CoreError::InvalidLayout(
                        "all_reduce_sum_f64 response length mismatch",
                    ));
                }
                decode_f64_slice(&resp)
            }
        }
    }

    fn all_reduce_min_u32(&self, local: u32) -> CoreResult<u32> {
        let mut guard = self
            .transport
            .lock()
            .map_err(|_| CoreError::Cancelled("TCP communicator mutex poisoned"))?;

        match &mut *guard {
            TcpTransport::SingleRank => Ok(local),
            TcpTransport::Coordinator { peers } => {
                let mut min_val = local;
                for peer in peers.iter_mut() {
                    let payload = recv_expected_frame(peer, OP_ALL_REDUCE_MIN_U32)?;
                    if payload.len() != 4 {
                        broadcast_error(peers, b"all_reduce_min_u32 payload length mismatch");
                        return Err(CoreError::InvalidLayout(
                            "all_reduce_min_u32 payload must be 4 bytes",
                        ));
                    }
                    let peer_val =
                        u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
                    min_val = min_val.min(peer_val);
                }
                let out_bytes = min_val.to_le_bytes();
                for peer in peers.iter_mut() {
                    send_frame(peer, OP_ALL_REDUCE_MIN_U32, &out_bytes)?;
                }
                Ok(min_val)
            }
            TcpTransport::Worker { coordinator } => {
                send_frame(coordinator, OP_ALL_REDUCE_MIN_U32, &local.to_le_bytes())?;
                let resp = recv_expected_frame(coordinator, OP_ALL_REDUCE_MIN_U32)?;
                if resp.len() != 4 {
                    return Err(CoreError::InvalidLayout(
                        "all_reduce_min_u32 response must be 4 bytes",
                    ));
                }
                Ok(u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]))
            }
        }
    }

    fn all_gather_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        let mut guard = self
            .transport
            .lock()
            .map_err(|_| CoreError::Cancelled("TCP communicator mutex poisoned"))?;

        match &mut *guard {
            TcpTransport::SingleRank => Ok(local.to_vec()),
            TcpTransport::Coordinator { peers } => {
                let expected_bytes = local.len() * 4;
                let mut gathered_bytes = Vec::with_capacity(self.world_size * expected_bytes);
                gathered_bytes.extend_from_slice(&encode_f32_slice(local));

                for peer in peers.iter_mut() {
                    let payload = recv_expected_frame(peer, OP_ALL_GATHER_F32)?;
                    if payload.len() != expected_bytes {
                        broadcast_error(peers, b"all_gather_f32 length mismatch");
                        return Err(CoreError::InvalidLayout(
                            "all_gather_f32 length mismatch across ranks",
                        ));
                    }
                    gathered_bytes.extend_from_slice(&payload);
                }

                for peer in peers.iter_mut() {
                    send_frame(peer, OP_ALL_GATHER_F32, &gathered_bytes)?;
                }
                decode_f32_slice(&gathered_bytes)
            }
            TcpTransport::Worker { coordinator } => {
                let req_bytes = encode_f32_slice(local);
                send_frame(coordinator, OP_ALL_GATHER_F32, &req_bytes)?;
                let resp = recv_expected_frame(coordinator, OP_ALL_GATHER_F32)?;
                if resp.len() != self.world_size * local.len() * 4 {
                    return Err(CoreError::InvalidLayout(
                        "all_gather_f32 response length mismatch",
                    ));
                }
                decode_f32_slice(&resp)
            }
        }
    }

    fn reduce_scatter_sum_f32(&self, full: &[f32]) -> CoreResult<Vec<f32>> {
        let w = self.world_size;
        if full.len() % w != 0 {
            return Err(CoreError::InvalidLayout(
                "reduce_scatter_sum_f32 buffer not divisible by world_size",
            ));
        }

        let mut guard = self
            .transport
            .lock()
            .map_err(|_| CoreError::Cancelled("TCP communicator mutex poisoned"))?;

        let chunk = full.len() / w;

        match &mut *guard {
            TcpTransport::SingleRank => Ok(full.to_vec()),
            TcpTransport::Coordinator { peers } => {
                let expected_bytes = full.len() * 4;
                let mut acc = full.to_vec();
                for peer in peers.iter_mut() {
                    let payload = recv_expected_frame(peer, OP_REDUCE_SCATTER_SUM_F32)?;
                    if payload.len() != expected_bytes {
                        broadcast_error(peers, b"reduce_scatter_sum_f32 length mismatch");
                        return Err(CoreError::InvalidLayout(
                            "reduce_scatter_sum_f32 length mismatch across ranks",
                        ));
                    }
                    accumulate_f32_bytes(&mut acc, &payload)?;
                }

                for (idx, peer) in peers.iter_mut().enumerate() {
                    let peer_rank = idx + 1;
                    let slice = &acc[peer_rank * chunk..(peer_rank + 1) * chunk];
                    let slice_bytes = encode_f32_slice(slice);
                    send_frame(peer, OP_REDUCE_SCATTER_SUM_F32, &slice_bytes)?;
                }
                Ok(acc[0..chunk].to_vec())
            }
            TcpTransport::Worker { coordinator } => {
                let req_bytes = encode_f32_slice(full);
                send_frame(coordinator, OP_REDUCE_SCATTER_SUM_F32, &req_bytes)?;
                let resp = recv_expected_frame(coordinator, OP_REDUCE_SCATTER_SUM_F32)?;
                if resp.len() != chunk * 4 {
                    return Err(CoreError::InvalidLayout(
                        "reduce_scatter_sum_f32 response length mismatch",
                    ));
                }
                decode_f32_slice(&resp)
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::Arc;

    const TEST_TIMEOUT: Duration = Duration::from_secs(5);

    fn run_all_collectives_for_world(world_size: usize) {
        let comms: Vec<Arc<TcpRankComm>> =
            TcpRankComm::new_world_loopback(world_size, TEST_TIMEOUT)
                .unwrap()
                .into_iter()
                .map(Arc::new)
                .collect();
        assert_eq!(comms.len(), world_size);

        for (r, comm) in comms.iter().enumerate() {
            assert_eq!(comm.rank(), r);
            assert_eq!(comm.world_size(), world_size);
        }

        // 1. all_reduce_sum_f32
        let f32_results: Vec<Vec<f32>> = std::thread::scope(|scope| {
            let handles: Vec<_> = comms
                .iter()
                .map(|c| {
                    let c = Arc::clone(c);
                    scope.spawn(move || {
                        let base = (c.rank() + 1) as f32;
                        c.all_reduce_sum_f32(&[base, base * 2.0, -base * 0.5])
                            .unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let expected_sum: f32 = (1..=world_size).map(|x| x as f32).sum();
        for res in &f32_results {
            assert_eq!(res.len(), 3);
            assert!((res[0] - expected_sum).abs() < 1e-6);
            assert!((res[1] - expected_sum * 2.0).abs() < 1e-6);
            assert!((res[2] + expected_sum * 0.5).abs() < 1e-6);
        }

        // 2. all_reduce_sum_f64
        let f64_results: Vec<Vec<f64>> = std::thread::scope(|scope| {
            let handles: Vec<_> = comms
                .iter()
                .map(|c| {
                    let c = Arc::clone(c);
                    scope.spawn(move || {
                        let base = (c.rank() + 1) as f64 * 1e-9;
                        c.all_reduce_sum_f64(&[1.0 + base, -2.5 * base]).unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let expected_base_f64: f64 = (1..=world_size).map(|x| x as f64 * 1e-9).sum();
        for res in &f64_results {
            assert_eq!(res.len(), 2);
            assert!((res[0] - (world_size as f64 + expected_base_f64)).abs() < 1e-12);
            assert!((res[1] + 2.5 * expected_base_f64).abs() < 1e-12);
        }

        // 3. all_reduce_min_u32
        let min_results: Vec<u32> = std::thread::scope(|scope| {
            let handles: Vec<_> = comms
                .iter()
                .map(|c| {
                    let c = Arc::clone(c);
                    scope.spawn(move || {
                        let val = 100 - (c.rank() as u32) * 7;
                        c.all_reduce_min_u32(val).unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let expected_min = 100 - ((world_size as u32) - 1) * 7;
        for &res in &min_results {
            assert_eq!(res, expected_min);
        }

        // 4. all_gather_f32
        let gather_results: Vec<Vec<f32>> = std::thread::scope(|scope| {
            let handles: Vec<_> = comms
                .iter()
                .map(|c| {
                    let c = Arc::clone(c);
                    scope.spawn(move || {
                        let r = c.rank() as f32;
                        c.all_gather_f32(&[r * 10.0, r * 10.0 + 1.0]).unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut expected_gather = Vec::with_capacity(world_size * 2);
        for r in 0..world_size {
            let rf = r as f32;
            expected_gather.push(rf * 10.0);
            expected_gather.push(rf * 10.0 + 1.0);
        }
        for res in &gather_results {
            assert_eq!(res, &expected_gather);
        }

        // 5. reduce_scatter_sum_f32
        let chunk = 2usize;
        let full_len = world_size * chunk;
        let scatter_results: Vec<Vec<f32>> = std::thread::scope(|scope| {
            let handles: Vec<_> = comms
                .iter()
                .map(|c| {
                    let c = Arc::clone(c);
                    scope.spawn(move || {
                        let r_scale = (c.rank() + 1) as f32;
                        let buf: Vec<f32> =
                            (0..full_len).map(|i| r_scale * ((i + 1) as f32)).collect();
                        c.reduce_scatter_sum_f32(&buf).unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (r, res) in scatter_results.iter().enumerate() {
            assert_eq!(res.len(), chunk);
            for (j, &val) in res.iter().enumerate() {
                let global_idx = r * chunk + j;
                let expected = expected_sum * ((global_idx + 1) as f32);
                assert!((val - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn tcp_loopback_2_rank_all_collectives() {
        run_all_collectives_for_world(2);
    }

    #[test]
    fn tcp_loopback_4_rank_all_collectives() {
        run_all_collectives_for_world(4);
    }

    #[test]
    fn tcp_loopback_2_rank_fp32_overflow_propagates_to_inf() {
        let comms: Vec<Arc<TcpRankComm>> = TcpRankComm::new_world_loopback(2, TEST_TIMEOUT)
            .unwrap()
            .into_iter()
            .map(Arc::new)
            .collect();

        let results: Vec<Vec<f32>> = std::thread::scope(|scope| {
            let handles: Vec<_> = comms
                .iter()
                .map(|c| {
                    let c = Arc::clone(c);
                    scope.spawn(move || c.all_reduce_sum_f32(&[3.0e38_f32, 1.5_f32]).unwrap())
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for res in &results {
            assert_eq!(res.len(), 2);
            assert!(res[0].is_infinite() && res[0].is_sign_positive());
            assert!((res[1] - 3.0_f32).abs() < 1e-6);
        }
    }

    #[test]
    fn tcp_hung_peer_returns_io_timeout_error() {
        let short_timeout = Duration::from_millis(100);
        let comms = TcpRankComm::new_world_loopback(2, short_timeout).unwrap();
        // Only rank 0 enters the collective while rank 1 remains idle (simulating a hung peer).
        let err = comms[0].all_reduce_sum_f32(&[1.0_f32]).unwrap_err();
        assert!(
            matches!(err, CoreError::IoError(_)),
            "expected CoreError::IoError on hung peer timeout, got {err:?}"
        );
    }

    #[test]
    fn tcp_single_rank_world_works_without_sockets() {
        let comms = TcpRankComm::new_world_loopback(1, TEST_TIMEOUT).unwrap();
        assert_eq!(comms.len(), 1);
        assert_eq!(comms[0].rank(), 0);
        assert_eq!(comms[0].world_size(), 1);
        assert_eq!(
            comms[0].all_reduce_sum_f32(&[1.0, 2.0]).unwrap(),
            vec![1.0, 2.0]
        );
        assert_eq!(comms[0].all_reduce_sum_f64(&[3.0]).unwrap(), vec![3.0]);
        assert_eq!(comms[0].all_reduce_min_u32(42).unwrap(), 42);
        assert_eq!(comms[0].all_gather_f32(&[5.0]).unwrap(), vec![5.0]);
        assert_eq!(comms[0].reduce_scatter_sum_f32(&[6.0]).unwrap(), vec![6.0]);
    }
}
