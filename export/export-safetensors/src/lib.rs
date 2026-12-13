//! `tensvode-export-safetensors` — Standard zero-hole contiguous SafeTensors serializer
//! backed by official `safetensors::serialize` and self-validated by `ParsedSafeTensors::parse_and_validate`
//! for guaranteed bidirectional HuggingFace ecosystem interoperability.

use safetensors::tensor::TensorView;
use std::collections::HashMap;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_safetensors::ParsedSafeTensors;

/// Serializes `(name, shape, fp32_values)` into standard zero-hole contiguous SafeTensors bytes,
/// verifying finiteness and round-tripping through both official `safetensors` and `ParsedSafeTensors`.
pub fn serialize_contiguous_safetensors_f32(
    tensors: &[(String, Vec<usize>, Vec<f32>)],
) -> CoreResult<Vec<u8>> {
    if tensors.is_empty() {
        return Err(CoreError::Config(
            "cannot export empty tensor list to SafeTensors",
        ));
    }

    let mut sorted: Vec<&(String, Vec<usize>, Vec<f32>)> = tensors.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));

    let mut raw_buffers: Vec<(&str, Vec<usize>, Vec<u8>)> = Vec::with_capacity(sorted.len());
    for (name, shape, values) in sorted {
        let expected_elems: usize = shape
            .iter()
            .copied()
            .try_fold(1_usize, usize::checked_mul)
            .ok_or(CoreError::InvalidLayout("tensor shape product overflow"))?;
        if expected_elems != values.len() {
            return Err(CoreError::InvalidLayout(
                "tensor shape product does not match FP32 value count during export",
            ));
        }
        let mut buf = Vec::with_capacity(
            values
                .len()
                .checked_mul(4)
                .ok_or(CoreError::InvalidLayout("tensor byte size overflow"))?,
        );
        for &v in values {
            if !v.is_finite() {
                return Err(CoreError::NumericalFault(
                    "refusing to export non-finite NaN/Inf weight into SafeTensors",
                ));
            }
            buf.extend_from_slice(&v.to_le_bytes());
        }
        raw_buffers.push((name.as_str(), shape.clone(), buf));
    }

    let mut views = Vec::with_capacity(raw_buffers.len());
    for (name, shape, buf) in &raw_buffers {
        let view = TensorView::new(safetensors::Dtype::F32, shape.clone(), buf)
            .map_err(|_| CoreError::InvalidLayout("safetensors TensorView construction failed"))?;
        views.push((*name, view));
    }

    let mut metadata = HashMap::new();
    metadata.insert("format".to_string(), "pt".to_string());
    metadata.insert(
        "exporter".to_string(),
        concat!("tensvode-", env!("CARGO_PKG_VERSION")).to_string(),
    );

    let out = safetensors::serialize(views, &Some(metadata))
        .map_err(|_| CoreError::ArtifactCorrupted("official safetensors::serialize failed"))?;

    // Mandatory round-trip structural zero-hole check through `loader-safetensors`!
    let _ = ParsedSafeTensors::parse_and_validate(&out)?;
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use safetensors::SafeTensors;

    #[test]
    fn exported_safetensors_roundtrips_with_official_huggingface_reader_and_rejects_nan() {
        let tensors = vec![
            (
                "model.layers.0.input_layernorm.weight".to_string(),
                vec![4],
                vec![1.0_f32, 1.0, 1.0, 1.0],
            ),
            (
                "model.embed_tokens.weight".to_string(),
                vec![2, 4],
                vec![0.1, 0.2, 0.3, 0.4, -0.1, -0.2, -0.3, -0.4],
            ),
        ];
        let bytes = serialize_contiguous_safetensors_f32(&tensors).unwrap();
        let official = SafeTensors::deserialize(&bytes).unwrap();
        assert_eq!(official.names().len(), 2);
        let parsed = ParsedSafeTensors::parse_and_validate(&bytes).unwrap();
        assert_eq!(
            parsed
                .tensor_f32_slice(&bytes, "model.layers.0.input_layernorm.weight")
                .unwrap(),
            vec![1.0, 1.0, 1.0, 1.0]
        );

        let bad = vec![("nan_w".to_string(), vec![1], vec![f32::NAN])];
        assert!(serialize_contiguous_safetensors_f32(&bad).is_err());
    }
}
