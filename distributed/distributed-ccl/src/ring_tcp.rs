//! Bandwidth-optimal `2*(N-1)/N` Ring AllReduce (`Reduce-Scatter` + `All-Gather`) over real
//! TCP / Thunderbolt-IP sockets (`std::net::TcpStream` with `TCP_NODELAY`) for multi-node
//! Apple Silicon and CUDA clusters (`P3-12`).

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Mutex;
use std::time::Duration;

use tensvode_core_error::{CoreError, CoreResult};

const RING_MAGIC: [u8; 4] = *b"TVRG";

struct RingLinks {
    next_tx: TcpStream,
    prev_rx: TcpStream,
}

/// Multi-host ring-topology collective communicator achieving `2*(N-1)/N` optimal bandwidth
/// scaling without a rank-0 star coordinator bottleneck.
pub struct RingAllReduceTcp {
    rank: usize,
    world_size: usize,
    links: Mutex<Option<RingLinks>>,
}

impl RingAllReduceTcp {
    /// Connects a full `world_size` ring over loopback TCP (`127.0.0.1:0`) for local cluster
    /// testing and multi-rank verification.
    pub fn new_world_loopback(world_size: usize, timeout: Duration) -> CoreResult<Vec<Self>> {
        if world_size == 0 {
            return Err(CoreError::Config("ring world_size must be >= 1"));
        }
        if world_size == 1 {
            return Ok(vec![Self {
                rank: 0,
                world_size: 1,
                links: Mutex::new(None),
            }]);
        }

        let mut listeners = Vec::with_capacity(world_size);
        let mut addrs = Vec::with_capacity(world_size);
        for _ in 0..world_size {
            let l = TcpListener::bind(("127.0.0.1", 0))
                .map_err(|e| CoreError::IoError(format!("ring bind failed: {e}")))?;
            addrs.push(
                l.local_addr()
                    .map_err(|e| CoreError::IoError(format!("ring local_addr failed: {e}")))?,
            );
            listeners.push(l);
        }

        let mut out: Vec<Option<Self>> = (0..world_size).map(|_| None).collect();
        std::thread::scope(|scope| -> CoreResult<()> {
            let mut handles = Vec::with_capacity(world_size);
            for (rank, listener) in listeners.into_iter().enumerate() {
                let next_addr = addrs[(rank + 1) % world_size];
                handles.push(scope.spawn(move || -> CoreResult<Self> {
                    Self::connect_ring_node(rank, world_size, listener, next_addr, timeout)
                }));
            }
            for (rank, h) in handles.into_iter().enumerate() {
                let node = h.join().map_err(|_| {
                    CoreError::IoError("ring connect thread panicked".to_string())
                })??;
                out[rank] = Some(node);
            }
            Ok(())
        })?;

        let mut nodes = Vec::with_capacity(world_size);
        for item in out {
            nodes.push(
                item.ok_or_else(|| CoreError::IoError("missing ring node after handshake".into()))?,
            );
        }
        Ok(nodes)
    }

    /// Connects a single host in a multi-machine ring (e.g., Thunderbolt-IP or 10GbE cluster),
    /// accepting `prev_rank` on `listener` while connecting to `next_rank_addr`.
    pub fn connect_ring_node(
        rank: usize,
        world_size: usize,
        listener: TcpListener,
        next_rank_addr: SocketAddr,
        timeout: Duration,
    ) -> CoreResult<Self> {
        if world_size <= 1 {
            return Ok(Self {
                rank,
                world_size: world_size.max(1),
                links: Mutex::new(None),
            });
        }
        let (tx, rx) = std::thread::scope(|s| -> CoreResult<(TcpStream, TcpStream)> {
            let accept_h = s.spawn(move || -> CoreResult<TcpStream> {
                let (stream, _) = listener
                    .accept()
                    .map_err(|e| CoreError::IoError(format!("ring accept failed: {e}")))?;
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(timeout));
                let _ = stream.set_write_timeout(Some(timeout));
                Ok(stream)
            });

            let mut conn = None;
            let connect_deadline = std::time::Instant::now() + timeout;
            loop {
                match TcpStream::connect_timeout(
                    &next_rank_addr,
                    Duration::from_millis(500).min(timeout),
                ) {
                    Ok(st) => {
                        let _ = st.set_nodelay(true);
                        let _ = st.set_read_timeout(Some(timeout));
                        let _ = st.set_write_timeout(Some(timeout));
                        conn = Some(st);
                        break;
                    }
                    Err(_) if std::time::Instant::now() < connect_deadline => {
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    Err(_) => break,
                }
            }
            let tx_stream = conn.ok_or_else(|| {
                CoreError::IoError(format!("ring connect to {next_rank_addr} timed out"))
            })?;
            let rx_stream = accept_h
                .join()
                .map_err(|_| CoreError::IoError("ring accept thread panicked".to_string()))??;
            Ok((tx_stream, rx_stream))
        })?;

        Ok(Self {
            rank,
            world_size,
            links: Mutex::new(Some(RingLinks {
                next_tx: tx,
                prev_rx: rx,
            })),
        })
    }

    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    #[must_use]
    pub const fn world_size(&self) -> usize {
        self.world_size
    }

    /// Executes exact bandwidth-optimal Ring AllReduce Sum (`Reduce-Scatter` + `All-Gather`)
    /// over `local`, supporting arbitrary non-divisible slice lengths.
    pub fn all_reduce_sum_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        if self.world_size <= 1 || local.is_empty() {
            return Ok(local.to_vec());
        }
        let n = self.world_size;
        let orig_len = local.len();
        let chunk_len = orig_len.div_ceil(n);
        let padded_len = chunk_len * n;
        let mut buf = vec![0.0_f32; padded_len];
        buf[..orig_len].copy_from_slice(local);

        let mut guard = self
            .links
            .lock()
            .map_err(|_| CoreError::Cancelled("ring communicator mutex poisoned"))?;
        let links = guard
            .as_mut()
            .ok_or(CoreError::Config("ring links uninitialized"))?;

        // Phase 1: Reduce-Scatter (N - 1 steps)
        for step in 0..(n - 1) {
            let send_chunk = (self.rank + n - step) % n;
            let recv_chunk = (self.rank + n - step - 1) % n;
            let send_slice = &buf[send_chunk * chunk_len..(send_chunk + 1) * chunk_len];
            let incoming = exchange_f32_chunk(&mut links.next_tx, &mut links.prev_rx, send_slice)?;
            let dst = &mut buf[recv_chunk * chunk_len..(recv_chunk + 1) * chunk_len];
            for (d, &v) in dst.iter_mut().zip(incoming.iter()) {
                *d += v;
            }
        }

        // Phase 2: All-Gather (N - 1 steps)
        for step in 0..(n - 1) {
            let send_chunk = (self.rank + 1 + n - step) % n;
            let recv_chunk = (self.rank + n - step) % n;
            let send_slice = &buf[send_chunk * chunk_len..(send_chunk + 1) * chunk_len];
            let incoming = exchange_f32_chunk(&mut links.next_tx, &mut links.prev_rx, send_slice)?;
            buf[recv_chunk * chunk_len..(recv_chunk + 1) * chunk_len].copy_from_slice(&incoming);
        }

        buf.truncate(orig_len);
        Ok(buf)
    }
}

fn exchange_f32_chunk(
    tx: &mut TcpStream,
    rx: &mut TcpStream,
    send_f32: &[f32],
) -> CoreResult<Vec<f32>> {
    let payload_len = send_f32.len() * 4;
    let mut frame = Vec::with_capacity(8 + payload_len);
    frame.extend_from_slice(&RING_MAGIC);
    frame.extend_from_slice(&(payload_len as u32).to_le_bytes());
    for &v in send_f32 {
        frame.extend_from_slice(&v.to_le_bytes());
    }

    let recv_bytes = std::thread::scope(|s| -> CoreResult<Vec<u8>> {
        let tx_h = s.spawn(|| -> CoreResult<()> {
            tx.write_all(&frame)
                .map_err(|e| CoreError::IoError(format!("ring send failed: {e}")))?;
            tx.flush()
                .map_err(|e| CoreError::IoError(format!("ring flush failed: {e}")))
        });

        let mut hdr = [0_u8; 8];
        rx.read_exact(&mut hdr)
            .map_err(|e| CoreError::IoError(format!("ring recv header failed: {e}")))?;
        if hdr[0..4] != RING_MAGIC {
            return Err(CoreError::ArtifactCorrupted("ring frame magic mismatch"));
        }
        let len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        if len != payload_len {
            return Err(CoreError::ArtifactCorrupted(
                "ring frame byte length mismatch",
            ));
        }
        let mut raw = vec![0_u8; len];
        rx.read_exact(&mut raw)
            .map_err(|e| CoreError::IoError(format!("ring recv payload failed: {e}")))?;

        tx_h.join()
            .map_err(|_| CoreError::IoError("ring send thread panicked".to_string()))??;
        Ok(raw)
    })?;

    Ok(recv_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn ring_allreduce_tcp_4ranks_matches_exact_sum_on_non_divisible_length() {
        let world = RingAllReduceTcp::new_world_loopback(4, Duration::from_secs(5)).unwrap();
        let len = 1027; // deliberately non-divisible by 4
        let inputs: Vec<Vec<f32>> = (0..4)
            .map(|r| {
                (0..len)
                    .map(|i| ((r + 1) as f32) * 0.25 + ((i % 13) as f32) * 0.1)
                    .collect()
            })
            .collect();

        let results: Vec<Vec<f32>> = std::thread::scope(|s| {
            let handles: Vec<_> = world
                .iter()
                .enumerate()
                .map(|(r, comm)| {
                    let inp = &inputs[r];
                    s.spawn(move || comm.all_reduce_sum_f32(inp).unwrap())
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for i in 0..len {
            let expected: f32 = (0..4).map(|r| inputs[r][i]).sum();
            for (r, res) in results.iter().enumerate() {
                assert!(
                    (res[i] - expected).abs() < 1e-4,
                    "rank {r} idx {i} mismatch: got={} expected={expected}",
                    res[i]
                );
            }
        }
    }

    #[test]
    #[ignore = "live two-host Apple Silicon / cluster RingAllReduceTcp benchmark"]
    fn live_cross_host_ring_allreduce_bench() {
        let rank: usize = std::env::var("TV_RING_RANK").unwrap().parse().unwrap();
        let world_size: usize = std::env::var("TV_RING_WORLD")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2);
        let listen = std::env::var("TV_RING_LISTEN").unwrap();
        let next_addr: SocketAddr = std::env::var("TV_RING_NEXT").unwrap().parse().unwrap();
        let elems: usize = std::env::var("TV_RING_ELEMS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4 * 1024 * 1024); // 16 MiB f32 tensor
        let iters: usize = std::env::var("TV_RING_ITERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(5);

        let listener = TcpListener::bind(&listen).unwrap();
        let comm = RingAllReduceTcp::connect_ring_node(
            rank,
            world_size,
            listener,
            next_addr,
            Duration::from_secs(30),
        )
        .unwrap();

        let input: Vec<f32> = (0..elems)
            .map(|i| ((rank + 1) as f32) + ((i % 17) as f32) * 0.125)
            .collect();
        // Warmup + timed runs
        let warm = comm.all_reduce_sum_f32(&input).unwrap();
        let expected_sum_ranks: f32 = (1..=world_size).map(|r| r as f32).sum();
        for (i, &v) in warm.iter().take(64).enumerate() {
            let exp = expected_sum_ranks + (world_size as f32) * ((i % 17) as f32) * 0.125;
            assert!((v - exp).abs() < 1e-3, "idx {i}: got {v} != {exp}");
        }

        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let out = comm.all_reduce_sum_f32(&input).unwrap();
            assert_eq!(out.len(), elems);
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        let avg_ms = (elapsed_s / iters as f64) * 1000.0;
        let tensor_mb = (elems * 4) as f64 / (1024.0 * 1024.0);
        let alg_bw_mb_s = tensor_mb / (elapsed_s / iters as f64);
        let bus_bw_mb_s = alg_bw_mb_s * (2.0 * (world_size - 1) as f64 / world_size as f64);
        println!(
            "RING_ALLREDUCE_LIVE rank={rank}/{world_size} elems={elems} ({tensor_mb:.1} MiB) iters={iters} avg_ms={avg_ms:.2} alg_bw={alg_bw_mb_s:.2} MiB/s bus_bw={bus_bw_mb_s:.2} MiB/s"
        );
    }
}
