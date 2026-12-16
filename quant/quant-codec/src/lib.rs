//! `tensvode-quant-codec` — Canonical bit-level quantization codecs for Tensvode:
//!
//! - [`float_cast`]: single-step bit-level RNE (`float.cast.v1`, Q06) and DeepSeek dynamic
//!   `UE8M0` FP8 activation quantization (`DS.2`).
//! - [`sym_affine`]: LSB0 bit packing/unpacking (`bits.pack.v1`, `bits.unpack.v1`), block
//!   geometry validation (`block.validate.v1`), symmetric integer `b in {2,3,4,6,8}` (`Q09`),
//!   separated affine zero-point vs float-bias / MLX (`affine.decode.v1`, `Q10`), and 1-bit sign.
//! - [`nf4_kquant`]: NF4 single & double-quant (`nf4.lookup.v1`, `scale.nested.v1`, `Q04`),
//!   dual NVFP4 (`nvfp4.micro_scale.v1`, `Q51`), standalone GGML `IQ2_S` (`Q56`), and standard
//!   GGML `Q4_0`/`Q8_0`/`Q4_K`/`Q6_K` (interleaved) (`Q10`).
//! - [`repack`]: lossless invertible `Q6_K` and `Q4_0` layout repacking (`layout.repack.v1`,
//!   `Q05`) and provenance-gated legacy v0 decoders (`Q03`).
//! - [`ds_source`]: DeepSeek-V4.1 native `MXFP4`, 2D `32x32` `FP8`, and block-diagonal `wo_a`
//!   BF16 unpacking (`ds.decode_source.v1`, `Q66`).
//! - [`ih4_swar`]: zero-LUT pure-ALU 4D implicit lattice SWAR codec (`tv.ds_ih4_swar_v1`, `Q75`)
//!   across all 9 half-bit rates `0.5..=4.5 bpw`.

mod affine;
pub mod ds_source;
pub mod float_cast;
mod ggml_std;
pub mod ih4_swar;
mod iq2s_grid;
pub mod nf4_kquant;
pub mod repack;
pub mod sym_affine;

#[cfg(test)]
mod tests;

pub use ds_source::{
    decode_ds_fp8_32x32, decode_ds_mxfp4_block, decode_mxfp4_pair, encode_ds_fp8_32x32,
    encode_ds_mxfp4_block, unpack_ds_wo_a_block_diag,
};
pub use float_cast::{
    CastPolicy, FloatFormat, cast_bits_to_f32, cast_bits_to_f32_strict,
    cast_bits_to_f32_with_policy, cast_f32_to_bits, cast_f32_to_bits_strict,
    cast_f32_to_bits_with_policy, ds_act_dequant_ue8m0, ds_act_quant_ue8m0,
    float_cast_bits_slice_to_f32, float_cast_f32_slice_to_bits, float_cast_slice,
};
pub use ih4_swar::{
    Ih4Rate, Ih4SwarTensor, decode_ih4_swar, encode_ih4_swar, ih4_butterfly_4, ih4_decode_quad_alu,
    ih4_ortho_transform_4, ih4_swar_dot_f32,
};
pub use nf4_kquant::{
    BlackwellNvfp4Tensor, KVALUES_FP4_DOUBLED, NF4_CODEBOOK, Nf4DoubleQuantTensor,
    decode_blackwell_nvfp4_g16, decode_blackwell_nvfp4_g16_raw, decode_ggml_nvfp4_g64,
    decode_iq2_s_blocks, decode_nested_kquant_scales_q4k, decode_nested_kquant_scales_q6k,
    decode_nested_nf4_scales, decode_nf4_blocks, decode_nf4_double_quant, decode_q4_0_standard,
    decode_q4_k_standard, decode_q6_k_standard, decode_q8_0_standard, encode_blackwell_nvfp4_g16,
    encode_nf4_blocks, encode_nf4_double_quant, encode_q4_0_standard, encode_q4_k_standard,
    encode_q6_k_standard, encode_q8_0_standard, get_scale_min_k4, nearest_nf4_nibble,
    nf4_lookup_tile, ue4m3_half_to_f32,
};
pub use repack::{
    LegacyProvenanceProof, RepackKind, decode_legacy_q6k_linear_v0, decode_legacy_q40_f32s_v0,
    decode_legacy_q80_f32s_v0, layout_repack, repack_q6k_interleaved_to_linear,
    repack_q6k_linear_to_interleaved, repack_q40_adjacent_to_split_half,
    repack_q40_split_half_to_adjacent,
};
pub use sym_affine::{
    AffineBiasBlockTensor, AffineZpBlockTensor, Bin1BlockTensor, SymIntBlockTensor,
    ValidatedBlockRange, bits_pack_lsb0, bits_unpack_lsb0, decode_affine_bias, decode_affine_zp,
    decode_bin1, decode_mlx_affine_u32, dequantize_sym_int, quantize_affine_bias,
    quantize_affine_zp, quantize_bin1, quantize_sym_int, try_float_bias_to_exact_zero_point,
    validate_block_storage,
};
