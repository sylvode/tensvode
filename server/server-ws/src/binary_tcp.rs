//! Raw binary TCP (`tv-tcp/v1`) stream codec sharing the same TCP port as HTTP/1.1 & WebSocket
//! via 2-byte `b"TV"` magic peek (zero `tokio`, zero `unsafe`, Spec §2.1 & §3.1).

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_server_stream::{FrameHeader, WIRE_HEADER_LEN, WIRE_MAGIC, WireFrame};

/// Peeks the first 2 bytes of a newly accepted `TcpStream` without consuming them.
/// Returns `true` if the connection speaks raw binary `tv-tcp/v1` (`b"TV"`).
pub fn is_raw_binary_tcp_stream(stream: &TcpStream) -> bool {
    let mut peek_buf = [0_u8; 2];
    match stream.peek(&mut peek_buf) {
        Ok(2) => peek_buf == WIRE_MAGIC,
        _ => false,
    }
}

/// Reads one length-prefixed `tv-rt/v1` [`WireFrame`] from a blocking TCP stream.
pub fn read_wire_frame(reader: &mut impl Read) -> CoreResult<WireFrame> {
    let mut hdr_bytes = [0_u8; WIRE_HEADER_LEN];
    reader
        .read_exact(&mut hdr_bytes)
        .map_err(|e| CoreError::IoError(format!("tv-tcp/v1 header read failed: {e}")))?;
    let header = FrameHeader::decode(&hdr_bytes)?;
    let mut payload = vec![0_u8; header.payload_len as usize];
    if !payload.is_empty() {
        reader
            .read_exact(&mut payload)
            .map_err(|e| CoreError::IoError(format!("tv-tcp/v1 payload read failed: {e}")))?;
    }
    WireFrame::new(
        header.kind,
        header.flags,
        header.track_id,
        header.codec_id,
        header.seq,
        header.pts_us,
        payload,
    )
}

/// Writes one `tv-rt/v1` [`WireFrame`] onto a blocking TCP stream and flushes immediately.
pub fn write_wire_frame(writer: &mut impl Write, frame: &WireFrame) -> CoreResult<()> {
    let raw = frame.encode()?;
    writer
        .write_all(&raw)
        .map_err(|e| CoreError::IoError(format!("tv-tcp/v1 frame write failed: {e}")))?;
    writer
        .flush()
        .map_err(|e| CoreError::IoError(format!("tv-tcp/v1 flush failed: {e}")))?;
    Ok(())
}

/// Pure `std::net::TcpStream` binary client speaking `tv-tcp/v1` directly over TCP.
pub struct BinaryTcpClient {
    stream: TcpStream,
}

impl BinaryTcpClient {
    pub fn connect(host_port: &str) -> CoreResult<Self> {
        let stream = TcpStream::connect(host_port)
            .map_err(|e| CoreError::IoError(format!("tv-tcp/v1 connect failed: {e}")))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));
        Ok(Self { stream })
    }

    pub fn send_frame(&mut self, frame: &WireFrame) -> CoreResult<()> {
        write_wire_frame(&mut self.stream, frame)
    }

    pub fn recv_frame(&mut self) -> CoreResult<WireFrame> {
        read_wire_frame(&mut self.stream)
    }

    pub fn set_read_timeout(&self, dur: Option<Duration>) -> CoreResult<()> {
        self.stream
            .set_read_timeout(dur)
            .map_err(|e| CoreError::IoError(format!("tv-tcp/v1 set_read_timeout failed: {e}")))
    }
}
