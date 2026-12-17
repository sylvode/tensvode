//! `tensvode-quant-core` — Canonical `FormatKey` registry, single-source-of-truth block geometry
//! table (including GGML `IQ2_S`, dual `NVFP4`, DeepSeek-V4.1 `FP8`/`MXFP4`/`IH-4 SWAR`/`OutPair`),
//! overflow-safe integer geometry arithmetic, 64 versioned `.v1` operator IDs, domain-tagged
//! `TVQ1:` SHA-256 digests, cooperative `CancelToken`, and `QuantErrorCode(50..=64)` re-exports.

pub mod format;
pub mod geometry;
pub mod ops_id;

pub use format::{
    BitOrder, BlockGeometry, FormatCapabilityBits, FormatDescriptor, FormatKey, FormatNamespace,
    FormatRegistry, QuantDomain, RoundingPolicy, ScaleType, UnderflowPolicy, VectorOrLatticeSpec,
    builtin_format_registry,
};
pub use geometry::{
    checked_align_up, checked_group_code_bytes, checked_groups_per_row,
    checked_matrix_storage_bytes, checked_numel_u64, checked_span_end,
};
pub use ops_id::{ALL_OP_IDS, AcceptanceKind, OpId, OpRegistryMeta};
pub use tensvode_core_dtype::DType;
pub use tensvode_core_error::{CoreError, CoreResult, QuantDiagnostic, QuantErrorCode};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest as Sha2Digest, Sha256};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Domain prefix prepended to every canonical semantic digest payload (`b"TVQ1:" + tag`).
pub const TVQ1_DOMAIN_PREFIX: &[u8] = b"TVQ1:";

/// 256-bit deterministic SHA-256 digest with canonical lowercase hex serialization.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Digest(pub [u8; 32]);

impl Digest {
    #[must_use]
    pub const fn zero() -> Self {
        Self([0_u8; 32])
    }

    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    #[must_use]
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for &b in &self.0 {
            out.push(HEX[usize::from(b >> 4)] as char);
            out.push(HEX[usize::from(b & 0x0f)] as char);
        }
        out
    }

    pub fn from_hex(s: &str) -> CoreResult<Self> {
        let bytes = s.as_bytes();
        if bytes.len() != 64 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Digest::from_hex",
                format!("expected 64 hex chars, got {}", bytes.len()),
            ));
        }
        let mut out = [0_u8; 32];
        for i in 0..32 {
            let hi = hex_nibble(bytes[i * 2])?;
            let lo = hex_nibble(bytes[i * 2 + 1])?;
            out[i] = (hi << 4) | lo;
        }
        Ok(Self(out))
    }

    /// Computes domain-tagged `SHA256(b"TVQ1:" || tag || 0x00 || payload)`.
    #[must_use]
    pub fn hash_domain(tag: &str, payload: &[u8]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(TVQ1_DOMAIN_PREFIX);
        hasher.update(tag.as_bytes());
        hasher.update([0_u8]);
        hasher.update(payload);
        let raw = hasher.finalize();
        let mut bytes = [0_u8; 32];
        bytes.copy_from_slice(&raw);
        Self(bytes)
    }

    /// Computes raw untagged `SHA256(payload)` (for file/segment leaf digests).
    #[must_use]
    pub fn hash_raw(payload: &[u8]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(payload);
        let raw = hasher.finalize();
        let mut bytes = [0_u8; 32];
        bytes.copy_from_slice(&raw);
        Self(bytes)
    }
}

/// Incremental streaming SHA-256 builder producing a raw [`Digest`] in O(1) RAM.
#[derive(Clone, Default)]
pub struct StreamingDigest {
    hasher: Sha256,
}

impl StreamingDigest {
    #[must_use]
    pub fn new() -> Self {
        Self {
            hasher: Sha256::new(),
        }
    }

    pub fn update(&mut self, chunk: &[u8]) {
        self.hasher.update(chunk);
    }

    #[must_use]
    pub fn finalize(self) -> Digest {
        let raw = self.hasher.finalize();
        let mut bytes = [0_u8; 32];
        bytes.copy_from_slice(&raw);
        Digest(bytes)
    }
}

fn hex_nibble(b: u8) -> CoreResult<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "Digest::from_hex",
            format!("invalid hex byte 0x{b:02x}"),
        )),
    }
}

impl fmt::Debug for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Digest({})", self.to_hex())
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl Serialize for Digest {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for Digest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::from_hex(&s).map_err(serde::de::Error::custom)
    }
}

/// Cooperative cancellation token propagated through all reference and orchestrated quant operators.
#[derive(Clone, Debug, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl CancelToken {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub fn check(&self, context: &'static str) -> CoreResult<()> {
        if self.is_cancelled() {
            return Err(CoreError::Cancelled(context));
        }
        Ok(())
    }
}

/// Deterministic canonical little-endian byte writer for `TVQ1:` digest computation.
#[derive(Clone, Debug, Default)]
pub struct CanonicalEncoder {
    buf: Vec<u8>,
}

impl CanonicalEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: Vec::with_capacity(256),
        }
    }

    pub fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub fn write_bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    pub fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    /// Writes a finite `f64` canonicalizing `-0.0` to `+0.0`, rejecting `NaN` / `±Inf`.
    pub fn write_finite_f64(&mut self, v: f64) -> CoreResult<()> {
        if !v.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "CanonicalEncoder::write_finite_f64",
                "non-finite float rejected in canonical digest stream",
            ));
        }
        let norm = if v == 0.0 { 0.0_f64 } else { v };
        self.buf.extend_from_slice(&norm.to_bits().to_le_bytes());
        Ok(())
    }

    pub fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.buf.extend_from_slice(s.as_bytes());
    }

    pub fn write_bytes(&mut self, b: &[u8]) {
        self.write_u64(b.len() as u64);
        self.buf.extend_from_slice(b);
    }

    pub fn write_digest(&mut self, d: &Digest) {
        self.buf.extend_from_slice(d.as_bytes());
    }

    #[must_use]
    pub fn finish_domain(self, tag: &str) -> Digest {
        Digest::hash_domain(tag, &self.buf)
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn t_q02_pos_builtin_registry_and_geometry_deterministic() {
        let reg = builtin_format_registry();
        let q40 = reg.resolve("ggml.q4_0_v1").unwrap();
        assert_eq!(q40.geometry.block_elems, 32);
        assert_eq!(q40.geometry.block_bytes, 18);
        assert_eq!(q40.geometry.ggml_type_id, Some(2));

        let iq2s = reg.resolve_ggml_type(22).unwrap();
        assert_eq!(iq2s.key.id, "ggml.iq2_s_v1");
        assert_eq!(iq2s.geometry.block_elems, 256);
        assert_eq!(iq2s.geometry.block_bytes, 82);

        let ggml_nv = reg.resolve("ggml.nvfp4.g64_ue4m3_v1").unwrap();
        let tv_nv = reg.resolve("tv.nvfp4.g16_e4m3_global_v1").unwrap();
        assert_ne!(ggml_nv.key.id, tv_nv.key.id);
        assert_eq!(ggml_nv.geometry.block_elems, 64);
        assert_eq!(tv_nv.geometry.block_elems, 16);

        let ih4 = reg.resolve("tv.ds_ih4_swar_v1").unwrap();
        assert_eq!(ih4.key.namespace, FormatNamespace::Tv);
        assert!(ih4.geometry.capabilities.decodable);

        assert_eq!(ALL_OP_IDS.len(), 64);
        let d1 = Digest::hash_domain("test", b"hello");
        let d2 = Digest::from_hex(&d1.to_hex()).unwrap();
        assert_eq!(d1, d2);
    }

    #[test]
    fn t_q02_neg_unknown_format_duplicate_reg_and_non_finite_rejected() {
        let mut reg = builtin_format_registry();
        let err = reg.resolve("tv.sym_int4_v99").unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::UnknownFormat));
        assert_eq!(err.cli_exit_code(), 50);

        let dup = reg.resolve("tv.sym_int4_v1").unwrap().clone();
        let dup_err = reg.register(dup).unwrap_err();
        assert_eq!(dup_err.quant_code(), Some(QuantErrorCode::UnknownFormat));

        let mut enc = CanonicalEncoder::new();
        let nan_err = enc.write_finite_f64(f64::NAN).unwrap_err();
        assert_eq!(
            nan_err.quant_code(),
            Some(QuantErrorCode::ScaleUnderflowOrNan)
        );

        let ovf = checked_numel_u64(&[u64::MAX, 2]).unwrap_err();
        assert_eq!(ovf.quant_code(), Some(QuantErrorCode::BlockGeometry));
    }
}
