//! Apple Silicon Metal GPU runtime, resident GEMV ops, and `Ds41MetalDecodePipe`.

mod decode_pipe;
mod metal_runtime;
mod resident_ops;

pub use decode_pipe::Ds41MetalDecodePipe;
pub use metal_runtime::Ds41SharedBuffer;
pub use resident_ops::{
    gpu_ds41_bf16_gemv, gpu_ds41_fp8_32x32_gemv, gpu_ds41_indexer_score_fp4, gpu_ds41_mxfp4_gemv,
    gpu_ds41_recommended_working_set_bytes, gpu_ds41_resident_gemv, gpu_ds41_resident_gemv_pair,
    gpu_ds41_resident_moe_fused, gpu_ds41_resident_qkv_fused, gpu_ds41_resident_sparse_attn_wo_ab,
    gpu_ds41_resident_wo_ab,
};
