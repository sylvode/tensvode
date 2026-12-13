//! `tensvode-loader-weights` — Deterministic external (HuggingFace Qwen2.5 / Llama-3.2 / ModernBERT
//! & GGUF) tensor name mapping into canonical Tensvode `ParamId` trees, multi-dtype (`F32`/`F16`/`BF16`/`FP8`)
//! loading, axis-order validation, and QKV / Gate+Up fusion & splitting.

use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_safetensors::ParsedSafeTensors;

#[derive(Clone, Debug, Default)]
pub struct LoadedWeightMap {
    pub tensors: BTreeMap<String, Vec<f32>>,
    pub shapes: BTreeMap<String, Vec<usize>>,
}

impl LoadedWeightMap {
    /// Loads all tensors from a verified `ParsedSafeTensors`, converting `F32`/`F16`/`BF16`/`FP8` to finite `f32`.
    pub fn from_safetensors(parsed: &ParsedSafeTensors, raw: &[u8]) -> CoreResult<Self> {
        let mut tensors = BTreeMap::new();
        let mut shapes = BTreeMap::new();
        for (name, meta) in &parsed.entries {
            let canonical = canonicalize_weight_name(name);
            let vals = parsed.tensor_as_f32_checked(raw, name)?;
            tensors.insert(canonical.clone(), vals);
            shapes.insert(canonical, meta.shape.as_slice().to_vec());
        }
        Ok(Self { tensors, shapes })
    }

    /// Inserts an explicit tensor checking that `shape.product() == data.len()`.
    pub fn insert_checked(
        &mut self,
        raw_name: &str,
        shape: Vec<usize>,
        data: Vec<f32>,
    ) -> CoreResult<String> {
        let expected: usize = shape
            .iter()
            .copied()
            .try_fold(1_usize, usize::checked_mul)
            .ok_or(CoreError::InvalidLayout("weight shape product overflow"))?;
        if expected != data.len() {
            return Err(CoreError::InvalidLayout(
                "weight tensor element count does not match shape",
            ));
        }
        let canonical = canonicalize_weight_name(raw_name);
        self.shapes.insert(canonical.clone(), shape);
        self.tensors.insert(canonical.clone(), data);
        Ok(canonical)
    }

    /// Assembles fused `layers.{l}.attn.qkv_proj.weight` (`[q_out + k_out + v_out, hidden]`) from separate `q_proj`, `k_proj`, `v_proj` rows.
    pub fn assemble_fused_qkv(&mut self, layer_idx: usize, hidden: usize) -> CoreResult<()> {
        let qk = format!("layers.{layer_idx}.attn.q_proj.weight");
        let kk = format!("layers.{layer_idx}.attn.k_proj.weight");
        let vk = format!("layers.{layer_idx}.attn.v_proj.weight");
        let (Some(q), Some(k), Some(v)) = (
            self.tensors.get(&qk),
            self.tensors.get(&kk),
            self.tensors.get(&vk),
        ) else {
            return Err(CoreError::ArtifactCorrupted(
                "missing q_proj/k_proj/v_proj for QKV assembly",
            ));
        };
        if hidden == 0 || q.len() % hidden != 0 || k.len() % hidden != 0 || v.len() % hidden != 0 {
            return Err(CoreError::InvalidLayout(
                "Q/K/V projection lengths are not multiples of hidden size",
            ));
        }
        let total_rows = (q.len() + k.len() + v.len()) / hidden;
        let mut fused = Vec::with_capacity(q.len() + k.len() + v.len());
        fused.extend_from_slice(q);
        fused.extend_from_slice(k);
        fused.extend_from_slice(v);
        let target = format!("layers.{layer_idx}.attn.qkv_proj.weight");
        self.shapes.insert(target.clone(), vec![total_rows, hidden]);
        self.tensors.insert(target, fused);
        Ok(())
    }

    /// Assembles fused `layers.{l}.ffn.gate_up_proj.weight` (`[2 * inter, hidden]`) from `gate_proj` and `up_proj`.
    pub fn assemble_fused_gate_up(&mut self, layer_idx: usize, hidden: usize) -> CoreResult<()> {
        let gk = format!("layers.{layer_idx}.ffn.gate_proj.weight");
        let uk = format!("layers.{layer_idx}.ffn.up_proj.weight");
        let (Some(g), Some(u)) = (self.tensors.get(&gk), self.tensors.get(&uk)) else {
            return Err(CoreError::ArtifactCorrupted(
                "missing gate_proj/up_proj for GateUp assembly",
            ));
        };
        if hidden == 0 || g.len() != u.len() || g.len() % hidden != 0 {
            return Err(CoreError::InvalidLayout(
                "gate_proj and up_proj dimensions incompatible",
            ));
        }
        let inter = g.len() / hidden;
        let mut fused = Vec::with_capacity(g.len() * 2);
        fused.extend_from_slice(g);
        fused.extend_from_slice(u);
        let target = format!("layers.{layer_idx}.ffn.gate_up_proj.weight");
        self.shapes.insert(target.clone(), vec![2 * inter, hidden]);
        self.tensors.insert(target, fused);
        Ok(())
    }
}

/// Maps HuggingFace (`Qwen2.5`, `Llama-3.2`, `ModernBERT`), GGUF (`blk.N.*`), and Tensvode native weight names deterministically.
#[must_use]
pub fn canonicalize_weight_name(external: &str) -> String {
    match external {
        "model.embed_tokens.weight"
        | "token_embd.weight"
        | "model.embeddings.tok_embeddings.weight" => {
            return "embed.tokens.weight".to_string();
        }
        "model.norm.weight" | "output_norm.weight" | "model.final_norm.weight" => {
            return "norm.final.weight".to_string();
        }
        "lm_head.weight" | "output.weight" | "decoder.weight" => {
            return "head.lm.weight".to_string();
        }
        "classifier.weight" | "score.weight" => {
            return "head.classify.weight".to_string();
        }
        "classifier.bias" | "score.bias" => {
            return "head.classify.bias".to_string();
        }
        _ => {}
    }

    let rest_opt = external
        .strip_prefix("model.layers.")
        .or_else(|| external.strip_prefix("model.encoder.layers."));
    if let Some(rest) = rest_opt {
        if let Some((idx_str, suffix)) = rest.split_once('.') {
            let mapped_suffix = match suffix {
                "input_layernorm.weight" | "attn_norm.weight" => "attn.norm.weight",
                "self_attn.q_proj.weight" => "attn.q_proj.weight",
                "self_attn.k_proj.weight" => "attn.k_proj.weight",
                "self_attn.v_proj.weight" => "attn.v_proj.weight",
                "self_attn.q_proj.bias" => "attn.q_proj.bias",
                "self_attn.k_proj.bias" => "attn.k_proj.bias",
                "self_attn.v_proj.bias" => "attn.v_proj.bias",
                "self_attn.q_norm.weight" => "attn.q_norm.weight",
                "self_attn.k_norm.weight" => "attn.k_norm.weight",
                "self_attn.o_proj.weight" | "attn.Wo.weight" => "attn.o_proj.weight",
                "attn.Wqkv.weight" => "attn.qkv_proj.weight",
                "post_attention_layernorm.weight" | "mlp_norm.weight" => "ffn.norm.weight",
                "mlp.gate_proj.weight" => "ffn.gate_proj.weight",
                "mlp.up_proj.weight" => "ffn.up_proj.weight",
                "mlp.Wi.weight" => "ffn.gate_up_proj.weight",
                "mlp.down_proj.weight" | "mlp.Wo.weight" => "ffn.down_proj.weight",
                other => other,
            };
            return format!("layers.{idx_str}.{mapped_suffix}");
        }
    }
    if let Some(rest) = external.strip_prefix("blk.") {
        if let Some((idx_str, suffix)) = rest.split_once('.') {
            let mapped_suffix = match suffix {
                "attn_norm.weight" => "attn.norm.weight",
                "attn_q.weight" => "attn.q_proj.weight",
                "attn_k.weight" => "attn.k_proj.weight",
                "attn_v.weight" => "attn.v_proj.weight",
                "attn_output.weight" => "attn.o_proj.weight",
                "ffn_norm.weight" => "ffn.norm.weight",
                "ffn_gate.weight" => "ffn.gate_proj.weight",
                "ffn_up.weight" => "ffn.up_proj.weight",
                "ffn_down.weight" => "ffn.down_proj.weight",
                other => other,
            };
            return format!("layers.{idx_str}.{mapped_suffix}");
        }
    }
    external.to_string()
}

/// Transposes a 2D row-major `[rows, cols]` weight matrix into `[cols, rows]` when external axis order differs.
pub fn transpose_2d_f32(src: &[f32], rows: usize, cols: usize) -> CoreResult<Vec<f32>> {
    if src.len() != rows.saturating_mul(cols) {
        return Err(CoreError::InvalidLayout("transpose_2d_f32 length mismatch"));
    }
    let mut dst = vec![0.0_f32; src.len()];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    Ok(dst)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn canonicalizes_qwen25_llama32_modernbert_and_gguf_names_and_fuses_qkv() {
        assert_eq!(
            canonicalize_weight_name("model.layers.3.self_attn.q_proj.weight"),
            "layers.3.attn.q_proj.weight"
        );
        assert_eq!(
            canonicalize_weight_name("model.layers.0.self_attn.q_proj.bias"),
            "layers.0.attn.q_proj.bias"
        );
        assert_eq!(
            canonicalize_weight_name("model.layers.5.attn.Wqkv.weight"),
            "layers.5.attn.qkv_proj.weight"
        );
        assert_eq!(
            canonicalize_weight_name("blk.3.ffn_gate.weight"),
            "layers.3.ffn.gate_proj.weight"
        );

        let mut wm = LoadedWeightMap::default();
        wm.insert_checked(
            "model.layers.0.self_attn.q_proj.weight",
            vec![4, 4],
            vec![1.0; 16],
        )
        .unwrap();
        wm.insert_checked(
            "model.layers.0.self_attn.k_proj.weight",
            vec![2, 4],
            vec![2.0; 8],
        )
        .unwrap();
        wm.insert_checked(
            "model.layers.0.self_attn.v_proj.weight",
            vec![2, 4],
            vec![3.0; 8],
        )
        .unwrap();
        wm.assemble_fused_qkv(0, 4).unwrap();
        assert_eq!(
            wm.shapes.get("layers.0.attn.qkv_proj.weight"),
            Some(&vec![8, 4])
        );
        assert_eq!(wm.tensors["layers.0.attn.qkv_proj.weight"].len(), 32);
    }
}
