//! Quantized KV-cache page sealing/decoding (`kv.encode.v1`, `kv.decode.v1`, `Q36`)
//! and tenant/prefix/lease-isolated slot rebinding (`kv.slot_rebind.v1`, `Q50`).

use crate::linear::{
    ActQuantMode, ActScales, QuantizedActivation, activation_dequantize, activation_quantize,
};
use crate::weights_decode::validate_non_neg_f16_scale;
use tensvode_core_dtype::f32_to_f16;
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
};
use tensvode_quant_ir::{validate_no_host_path, validate_non_empty_id};

const KV_PAGE_DOMAIN: &str = "kv_page";
const KV_LCP_KEY_DOMAIN: &str = "kv_lcp_key";

/// Canonical quantized KV-cache page wire protocol (`Q36`, `DS.3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KvStateProtocol {
    /// Window KV: `FP8 E4M3FN` with `G=32` `UE8M0` scales.
    Fp8G32Ue8m0V1,
    /// Compressed KV: `FP4 E2M1` with `G=16` `FP8 E4M3` micro-scales + `FP32` global scale.
    Fp4G16E4m3V1,
    /// Indexer K/Q: `FP4 E2M1` with `G=32` `UE8M0` scales.
    Fp4G32Ue8m0V1,
    /// Symmetric `INT8` (`[-127, 127]`) with per-row `FP16` store-then-read scales.
    Int8F16ScaleV1,
}

impl KvStateProtocol {
    /// Encodes the protocol discriminator deterministically into a `TVQ1:` digest stream.
    pub fn canonical_encode(self, enc: &mut CanonicalEncoder) {
        let tag = match self {
            Self::Fp8G32Ue8m0V1 => 1_u8,
            Self::Fp4G16E4m3V1 => 2_u8,
            Self::Fp4G32Ue8m0V1 => 3_u8,
            Self::Int8F16ScaleV1 => 4_u8,
        };
        enc.write_u8(tag);
    }

    /// Canonical wire string name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp8G32Ue8m0V1 => "kv.fp8_g32_ue8m0.v1",
            Self::Fp4G16E4m3V1 => "kv.fp4_g16_e4m3.v1",
            Self::Fp4G32Ue8m0V1 => "kv.fp4_g32_ue8m0.v1",
            Self::Int8F16ScaleV1 => "kv.int8_f16_scale.v1",
        }
    }
}

/// Key or Value tensor role carried by a [`SealedKvPage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KvRole {
    K,
    V,
}

impl KvRole {
    /// Encodes the KV role discriminator into a `TVQ1:` stream.
    pub fn canonical_encode(self, enc: &mut CanonicalEncoder) {
        match self {
            Self::K => enc.write_u8(0),
            Self::V => enc.write_u8(1),
        }
    }
}

/// Cryptographically sealed quantized KV-cache page (`kv.encode.v1` / `kv.decode.v1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SealedKvPage {
    pub protocol: KvStateProtocol,
    pub role: KvRole,
    pub layer_id: u32,
    pub start_pos: u64,
    pub valid_len: u32,
    pub head_dim: u32,
    pub payload: Vec<u8>,
    pub scales: Vec<u8>,
    pub page_digest: Digest,
}

impl SealedKvPage {
    /// Computes the canonical `TVQ1:kv_page` SHA-256 digest over metadata, payload, and scales.
    #[must_use]
    pub fn compute_digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        self.protocol.canonical_encode(&mut enc);
        self.role.canonical_encode(&mut enc);
        enc.write_u32(self.layer_id);
        enc.write_u64(self.start_pos);
        enc.write_u32(self.valid_len);
        enc.write_u32(self.head_dim);
        enc.write_bytes(&self.payload);
        enc.write_bytes(&self.scales);
        enc.finish_domain(KV_PAGE_DOMAIN)
    }

    /// Verifies `self.page_digest` against freshly computed content digest (exit 62 on mismatch).
    pub fn verify_digest(&self) -> CoreResult<()> {
        let expected = self.compute_digest();
        if self.page_digest != expected {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "SealedKvPage::verify_digest",
                format!(
                    "sealed KV page digest mismatch: recorded {}, computed {}",
                    self.page_digest, expected
                ),
            ));
        }
        Ok(())
    }
}

/// Encodes and cryptographically seals a `[valid_len, head_dim]` K or V tile (`kv.encode.v1`, `Q36`).
#[allow(clippy::too_many_arguments)]
pub fn kv_encode(
    values: &[f32],
    protocol: KvStateProtocol,
    role: KvRole,
    layer_id: u32,
    start_pos: u64,
    valid_len: u32,
    head_dim: u32,
    cancel: &CancelToken,
) -> CoreResult<SealedKvPage> {
    cancel.check("kv.encode.v1")?;
    let rows = valid_len as usize;
    let cols = head_dim as usize;
    if rows == 0 || cols == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "kv.encode.v1",
            format!("valid_len ({valid_len}) and head_dim ({head_dim}) must be >= 1"),
        ));
    }
    let total = rows.checked_mul(cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "kv.encode.v1",
            "KV page element count overflow",
        )
    })?;
    if values.len() != total {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "kv.encode.v1",
            format!(
                "values len {} != valid_len*head_dim ({total})",
                values.len()
            ),
        ));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "kv.encode.v1",
            "non-finite KV value rejected",
        ));
    }

    let (payload, scales) = match protocol {
        KvStateProtocol::Fp8G32Ue8m0V1 => {
            let aq =
                activation_quantize(values, rows, cols, ActQuantMode::Fp8E4M3G32Ue8m0, cancel)?;
            let ActScales::Ue8m0(sc) = aq.scales else {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "kv.encode.v1",
                    "unexpected scale representation for Fp8G32Ue8m0V1",
                ));
            };
            (aq.codes, sc)
        }
        KvStateProtocol::Fp4G32Ue8m0V1 => {
            let aq =
                activation_quantize(values, rows, cols, ActQuantMode::Fp4E2M1G32Ue8m0, cancel)?;
            let ActScales::Ue8m0(sc) = aq.scales else {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "kv.encode.v1",
                    "unexpected scale representation for Fp4G32Ue8m0V1",
                ));
            };
            (aq.codes, sc)
        }
        KvStateProtocol::Fp4G16E4m3V1 => {
            let aq = activation_quantize(values, rows, cols, ActQuantMode::Fp4E2M1G16E4M3, cancel)?;
            let ActScales::E4m3WithGlobal {
                micro_scales,
                global_scale,
            } = aq.scales
            else {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "kv.encode.v1",
                    "unexpected scale representation for Fp4G16E4m3V1",
                ));
            };
            let mut packed_scales = Vec::with_capacity(4 + micro_scales.len());
            let norm_g = if global_scale == 0.0 {
                0.0_f32
            } else {
                global_scale
            };
            packed_scales.extend_from_slice(&norm_g.to_le_bytes());
            packed_scales.extend_from_slice(&micro_scales);
            (aq.codes, packed_scales)
        }
        KvStateProtocol::Int8F16ScaleV1 => encode_kv_int8_f16(values, rows, cols)?,
    };

    let mut page = SealedKvPage {
        protocol,
        role,
        layer_id,
        start_pos,
        valid_len,
        head_dim,
        payload,
        scales,
        page_digest: Digest::zero(),
    };
    page.page_digest = page.compute_digest();
    Ok(page)
}

fn encode_kv_int8_f16(values: &[f32], rows: usize, cols: usize) -> CoreResult<(Vec<u8>, Vec<u8>)> {
    let mut payload = Vec::with_capacity(rows * cols);
    let mut scales = Vec::with_capacity(rows * 2);
    for r in 0..rows {
        let row = &values[r * cols..(r + 1) * cols];
        let amax = row.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let (s_bits, s_eff) = if amax == 0.0 {
            (0x0000_u16, 0.0_f32)
        } else {
            let s_raw = amax / 127.0_f32;
            let bits = f32_to_f16(s_raw);
            let eff = validate_non_neg_f16_scale(bits, "kv.encode.v1")?;
            if eff == 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "kv.encode.v1",
                    format!("non-zero KV INT8 row scale {s_raw:e} underflowed FP16 to 0"),
                ));
            }
            (bits, eff)
        };
        scales.extend_from_slice(&s_bits.to_le_bytes());
        for &v in row {
            let q = if s_eff == 0.0 {
                0_i8
            } else {
                (v / s_eff).round_ties_even().clamp(-127.0, 127.0) as i8
            };
            payload.push(q as u8);
        }
    }
    Ok((payload, scales))
}

/// Verifies integrity and decodes a [`SealedKvPage`] back to FP32 `[valid_len, head_dim]`
/// (`kv.decode.v1`, `Q36`).
pub fn kv_decode(
    page: &SealedKvPage,
    expected_protocol: KvStateProtocol,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    cancel.check("kv.decode.v1")?;
    if page.protocol != expected_protocol {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "kv.decode.v1",
            format!(
                "KV protocol mismatch: page has {:?}, expected {expected_protocol:?}",
                page.protocol
            ),
        ));
    }
    page.verify_digest()?;
    let rows = page.valid_len as usize;
    let cols = page.head_dim as usize;
    if rows == 0 || cols == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "kv.decode.v1",
            "valid_len and head_dim must be >= 1",
        ));
    }

    match page.protocol {
        KvStateProtocol::Fp8G32Ue8m0V1 => {
            let aq = QuantizedActivation {
                mode: ActQuantMode::Fp8E4M3G32Ue8m0,
                rows,
                cols,
                group_size: 32,
                codes: page.payload.clone(),
                scales: ActScales::Ue8m0(page.scales.clone()),
            };
            activation_dequantize(&aq, cancel)
        }
        KvStateProtocol::Fp4G32Ue8m0V1 => {
            let aq = QuantizedActivation {
                mode: ActQuantMode::Fp4E2M1G32Ue8m0,
                rows,
                cols,
                group_size: 32,
                codes: page.payload.clone(),
                scales: ActScales::Ue8m0(page.scales.clone()),
            };
            activation_dequantize(&aq, cancel)
        }
        KvStateProtocol::Fp4G16E4m3V1 => {
            if page.scales.len() < 4 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "kv.decode.v1",
                    "Fp4G16E4m3V1 scales missing 4-byte global_scale header",
                ));
            }
            let global_scale = f32::from_le_bytes([
                page.scales[0],
                page.scales[1],
                page.scales[2],
                page.scales[3],
            ]);
            let aq = QuantizedActivation {
                mode: ActQuantMode::Fp4E2M1G16E4M3,
                rows,
                cols,
                group_size: 16,
                codes: page.payload.clone(),
                scales: ActScales::E4m3WithGlobal {
                    micro_scales: page.scales[4..].to_vec(),
                    global_scale,
                },
            };
            activation_dequantize(&aq, cancel)
        }
        KvStateProtocol::Int8F16ScaleV1 => {
            let total = rows.checked_mul(cols).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "kv.decode.v1",
                    "KV decode element count overflow",
                )
            })?;
            if page.payload.len() != total || page.scales.len() != rows * 2 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "kv.decode.v1",
                    "Int8F16ScaleV1 payload or scales buffer length mismatch",
                ));
            }
            let mut out = Vec::with_capacity(total);
            for r in 0..rows {
                let s_bits = u16::from_le_bytes([page.scales[r * 2], page.scales[r * 2 + 1]]);
                let scale = validate_non_neg_f16_scale(s_bits, "kv.decode.v1")?;
                for &raw_q in &page.payload[r * cols..(r + 1) * cols] {
                    let q = raw_q as i8;
                    if q == i8::MIN {
                        return Err(CoreError::quant(
                            QuantErrorCode::BlockGeometry,
                            "kv.decode.v1",
                            "reserved symmetric INT8 sentinel -128 rejected in KV page",
                        ));
                    }
                    let val = f32::from(q) * scale;
                    if !val.is_finite() {
                        return Err(CoreError::quant(
                            QuantErrorCode::ScaleUnderflowOrNan,
                            "kv.decode.v1",
                            "KV INT8 decode overflowed f32",
                        ));
                    }
                    out.push(val);
                }
            }
            Ok(out)
        }
    }
}

/// Active KV-cache execution slot lease tracked by the runtime (`kv.slot_rebind.v1`, `Q50`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvSlotLease {
    pub slot_id: u32,
    pub generation: u64,
    pub isolation_domain: String,
    pub binding_id: Digest,
    pub state_id: Digest,
    pub kv_protocol: KvStateProtocol,
    pub token_prefix: Vec<u32>,
    /// Number of active in-flight hardware/request references pinning this slot.
    pub in_flight_refs: u32,
}

/// Incoming request snapshot and token prefix seeking to bind or reuse a KV slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvRebindRequest {
    pub target_generation: u64,
    pub isolation_domain: String,
    pub binding_id: Digest,
    pub state_id: Digest,
    pub kv_protocol: KvStateProtocol,
    pub token_prefix: Vec<u32>,
}

/// Specific reason a dormant KV slot cannot be reused and must be invalidated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InvalidateReason {
    GenerationChanged,
    BindingChanged,
    StateIdChanged,
    ProtocolChanged,
    PrefixMismatch,
}

/// Result of `kv.slot_rebind.v1` (`Q50`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlotRebindOutcome {
    Reuse {
        slot_id: u32,
        matched_prefix_len: usize,
        lcp_key_digest: Digest,
    },
    Invalidate {
        slot_id: u32,
        reason: InvalidateReason,
    },
}

/// Computes canonical tenant/binding/state/protocol-isolated LCP prefix digest (`Q36`).
#[must_use]
pub fn compute_kv_lcp_key(
    isolation_domain: &str,
    binding_id: &Digest,
    state_id: &Digest,
    kv_protocol: KvStateProtocol,
    token_prefix: &[u32],
) -> Digest {
    let mut enc = CanonicalEncoder::new();
    enc.write_str(isolation_domain);
    enc.write_digest(binding_id);
    enc.write_digest(state_id);
    kv_protocol.canonical_encode(&mut enc);
    enc.write_u64(token_prefix.len() as u64);
    for &tok in token_prefix {
        enc.write_u32(tok);
    }
    enc.finish_domain(KV_LCP_KEY_DOMAIN)
}

/// Validates KV slot reuse vs invalidation against tenant isolation, snapshot generation,
/// binding/state/protocol identity, exact token prefix, and active in-flight leases
/// (`kv.slot_rebind.v1`, `Q50`).
///
/// - Cross-tenant `isolation_domain` collision ALWAYS returns
///   [`QuantErrorCode::SnapshotLeaseConflict`] (exit 64).
/// - Violating an active in-flight lease (`in_flight_refs > 0` with any snapshot/state/prefix
///   divergence) returns [`QuantErrorCode::SnapshotLeaseConflict`] (exit 64).
/// - Exact match across `(isolation_domain, generation, binding_id, state_id, kv_protocol,
///   exact_token_prefix)` returns [`SlotRebindOutcome::Reuse`].
/// - Any non-tenant mismatch with `in_flight_refs == 0` returns [`SlotRebindOutcome::Invalidate`].
pub fn kv_slot_rebind(
    lease: &KvSlotLease,
    req: &KvRebindRequest,
    cancel: &CancelToken,
) -> CoreResult<SlotRebindOutcome> {
    cancel.check("kv.slot_rebind.v1")?;
    validate_non_empty_id("KvSlotLease.isolation_domain", &lease.isolation_domain)?;
    validate_no_host_path("KvSlotLease.isolation_domain", &lease.isolation_domain)?;
    validate_non_empty_id("KvRebindRequest.isolation_domain", &req.isolation_domain)?;
    validate_no_host_path("KvRebindRequest.isolation_domain", &req.isolation_domain)?;

    if lease.isolation_domain != req.isolation_domain {
        return Err(CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "kv.slot_rebind.v1",
            format!(
                "cross-tenant KV slot collision: slot {} belongs to `{}`, request is `{}`",
                lease.slot_id, lease.isolation_domain, req.isolation_domain
            ),
        ));
    }

    let mismatch = if lease.generation != req.target_generation {
        Some(InvalidateReason::GenerationChanged)
    } else if lease.binding_id != req.binding_id {
        Some(InvalidateReason::BindingChanged)
    } else if lease.state_id != req.state_id {
        Some(InvalidateReason::StateIdChanged)
    } else if lease.kv_protocol != req.kv_protocol {
        Some(InvalidateReason::ProtocolChanged)
    } else if lease.token_prefix != req.token_prefix {
        Some(InvalidateReason::PrefixMismatch)
    } else {
        None
    };

    match mismatch {
        None => {
            let lcp_key_digest = compute_kv_lcp_key(
                &req.isolation_domain,
                &req.binding_id,
                &req.state_id,
                req.kv_protocol,
                &req.token_prefix,
            );
            Ok(SlotRebindOutcome::Reuse {
                slot_id: lease.slot_id,
                matched_prefix_len: req.token_prefix.len(),
                lcp_key_digest,
            })
        }
        Some(reason) => {
            if lease.in_flight_refs > 0 {
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "kv.slot_rebind.v1",
                    format!(
                        "cannot invalidate/rebind active KV slot {} ({} in-flight refs) on {reason:?}",
                        lease.slot_id, lease.in_flight_refs
                    ),
                ));
            }
            Ok(SlotRebindOutcome::Invalidate {
                slot_id: lease.slot_id,
                reason,
            })
        }
    }
}
