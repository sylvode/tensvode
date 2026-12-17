//! Apple Silicon Metal 4 NAX batched `M = 1..8` verify runtime and pipeline.

mod batch_ops;
mod encode_kernels;
mod metal_runtime;
mod pipe_attn;
mod pipe_source_moe;

pub use batch_ops::{
    gpu_ds41_batch_bidir_attn_wo_ab, gpu_ds41_batch_gemm, gpu_ds41_batch_gemm_group,
    gpu_ds41_batch_moe_dedup, gpu_ds41_batch_sparse_attn_wo_ab,
};
pub use metal_runtime::gpu_ds41_metal4_nax_active;
pub use pipe_attn::Ds41MetalVerifyPipe;
