//! `tensvode-quant-ir` — Three-layer identity-decoupled quantization IR (`Q07`, `Q17`, `DS.2`–`DS.4`):
//!
//! - [`param`]: `ParamKey`, `ExpertOrigin`, `ParamRole`, half-open `SliceRange`, and DeepSeek-V4.1
//!   dual-namespace tensor name normalization.
//! - [`descriptor`]: `RotationOrder`, `TransformDescriptor`, `CorrectionDescriptor`,
//!   `DraftDescriptor`, and `QuantSpec` (also re-exported from [`binding`]).
//! - [`binding`]: `Variant`, `ResidencyKind`, `Binding`, `QuantBindingTable`, and
//!   `PinnedQuantSnapshot`.
//! - [`port`]: `Conversion` (§4.2), `ActivationQuantProtocol`, `QuantPortSpec` (D08 5-dimensional
//!   compatibility enforcement), and `classify_port_transition`.
//! - [`json_int`]: Safe `> 2^53 - 1` 64-bit integer canonical JSON decimal string codecs
//!   (`u64_as_dec_string`, `i64_as_dec_string`, and `serde_json::Value` helpers).

pub mod binding;
pub mod descriptor;
pub mod handoff_contract;
pub mod json_int;
pub mod param;
pub mod port;

#[cfg(test)]
mod tests;

pub use binding::{
    BINDING_PLACEMENT_DOMAIN, BINDING_TABLE_DOMAIN, Binding, PINNED_SNAPSHOT_DOMAIN,
    PinnedQuantSnapshot, QuantBindingTable, ResidencyKind, VARIANT_DOMAIN, Variant,
};
pub use descriptor::{
    CORRECTION_DESC_DOMAIN, CorrectionDescriptor, DRAFT_DESC_DOMAIN, DraftDescriptor,
    QUANT_SPEC_DOMAIN, QuantSpec, RotationOrder, TRANSFORM_DESC_DOMAIN, TransformDescriptor,
};
pub use handoff_contract::{
    UNIFIED_HANDOFF_DOMAIN, UNIFIED_HANDOFF_SCHEMA_V1, UnifiedApprovedVariant,
    UnifiedHandoffManifest,
};
pub use json_int::{
    MAX_SAFE_JSON_I64, MAX_SAFE_JSON_U64, MIN_SAFE_JSON_I64, decode_i64_json_safe,
    decode_u64_json_safe, encode_i64_json_safe, encode_u64_json_safe, i64_as_dec_string,
    parse_canonical_i64_dec, parse_canonical_u64_dec, u64_as_dec_string,
};
pub use param::{
    ExpertOrigin, PARAM_KEY_DOMAIN, ParamKey, ParamRole, SliceRange, normalize_ds41_tensor_name,
};
pub use port::{
    ActivationQuantProtocol, Conversion, PORT_SPEC_DOMAIN, QuantPortSpec, classify_port_transition,
    dtype_serde, quant_error_code_serde,
};
pub use tensvode_quant_core::{
    ALL_OP_IDS, AcceptanceKind, CanonicalEncoder, CoreError, CoreResult, DType, Digest, FormatKey,
    OpId, OpRegistryMeta, QuantDomain, QuantErrorCode,
};

/// Encodes `QuantDomain` deterministically into a `TVQ1:` canonical byte stream.
pub(crate) fn encode_quant_domain(domain: QuantDomain, enc: &mut CanonicalEncoder) {
    let tag = match domain {
        QuantDomain::Weight => 0_u8,
        QuantDomain::Activation => 1_u8,
        QuantDomain::KvCache => 2_u8,
        QuantDomain::OptimizerState => 3_u8,
        QuantDomain::Table => 4_u8,
    };
    enc.write_u8(tag);
}

/// Rejects empty or whitespace-only logical identifiers with `QuantErrorCode::BlockGeometry` (exit 52).
pub fn validate_non_empty_id(field: &str, value: &str) -> CoreResult<()> {
    if value.trim().is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "validate_non_empty_id",
            format!("{field} must be non-empty"),
        ));
    }
    Ok(())
}

/// Rejects host absolute paths, Windows drive/UNC paths, `file://` URIs, `~/` home paths,
/// path traversal (`..`), and ASCII control characters (`QuantErrorCode::ClosureIncomplete`, exit 58).
pub fn validate_no_host_path(field: &str, value: &str) -> CoreResult<()> {
    if value.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "validate_no_host_path",
            format!("{field} contains forbidden control character"),
        ));
    }
    if value.starts_with('/') || value.starts_with('\\') || value.starts_with("~/") || value == "~"
    {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "validate_no_host_path",
            format!("{field} `{value}` leaks a host absolute or home path"),
        ));
    }
    if value.contains('\\') {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "validate_no_host_path",
            format!("{field} `{value}` contains forbidden backslash host path separator"),
        ));
    }
    if value.contains("..") {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "validate_no_host_path",
            format!("{field} `{value}` contains forbidden `..` path traversal"),
        ));
    }
    let lower = value.to_ascii_lowercase();
    if lower.contains("file://")
        || lower.contains("/users/")
        || lower.contains("/home/")
        || lower.contains("/root/")
        || lower.contains("/private/var/")
        || lower.contains("/tmp/")
        || lower.contains("/volumes/")
    {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "validate_no_host_path",
            format!("{field} `{value}` leaks a host filesystem path"),
        ));
    }
    // Reject Windows drive-letter prefixes such as `C:/...` or embedded `D:/...` while allowing `cuda:0`.
    let bytes = value.as_bytes();
    for i in 0..bytes.len() {
        let boundary = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if boundary
            && bytes[i].is_ascii_alphabetic()
            && bytes.get(i + 1) == Some(&b':')
            && matches!(bytes.get(i + 2), Some(b'/' | b'\\'))
        {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "validate_no_host_path",
                format!("{field} `{value}` leaks a Windows drive path"),
            ));
        }
    }
    Ok(())
}
