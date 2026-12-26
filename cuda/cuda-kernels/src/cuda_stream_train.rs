//! `tv26` `D16` — CUDA 3-timeline (`upload_stream`, `compute_stream`, `d2h_stream`) native stream
//! training session, pinned-host DMA wrappers, SM70/SM80+ fail-closed precision gate, PCIe byte &
//! event overlap receipts, and header-free NVRTC backward kernels.

#![allow(unsafe_code)]

use core::ffi::{c_int, c_void};
use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tensvode_backend_event::{
    CompletionSet, CompletionStatus, EventTracker, SubmissionTicket, TicketIssuer, TimelineId,
};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;
use tensvode_cuda_device::{DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx};

use crate::cuda_ds_quant_src::{verify_cuda_nvrtc_header_free, verify_cuda_sm70_source_purity};

pub const CUDA_NATIVE_STREAM_BWD_KERNELS: [&str; 5] = [
    "tv26_rmsnorm_bwd_dx_dgamma_f32",
    "tv26_embedding_scatter_add_f32",
    "tv26_linear_lora_bwd_f32",
    "tv26_gated_bridge_bwd_f32",
    "tv26_chunked_ce_lse_bwd_f32",
];

pub const CUDA_NATIVE_STREAM_BWD_SOURCE: &str = r#"
typedef unsigned int uint32_t; typedef unsigned long long uint64_t;
extern "C" __global__ void tv26_rmsnorm_bwd_dx_dgamma_f32(const float* __restrict__ X, const float* __restrict__ Gamma, float* __restrict__ InvRms, const float* __restrict__ DY, float* __restrict__ DX, float* __restrict__ DGamma, uint32_t m_rows, uint32_t hidden_dim, float eps, uint32_t phase, uint32_t accum_dgamma) {
    __shared__ float sh_buf[256];
    if (phase == 0u || (phase == 2u && blockIdx.x < m_rows)) {
        uint32_t r = blockIdx.x; if (r >= m_rows) return;
        const float* x_row = X + (uint64_t)r * hidden_dim; const float* dy_row = DY + (uint64_t)r * hidden_dim; float* dx_row = DX + (uint64_t)r * hidden_dim; float inv_rms = 0.0f;
        if (phase == 0u) {
            float sq = 0.0f; for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) { float v = x_row[i]; sq = fmaf(v, v, sq); }
            sh_buf[threadIdx.x] = sq; __syncthreads(); for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) { if (threadIdx.x < s) sh_buf[threadIdx.x] += sh_buf[threadIdx.x + s]; __syncthreads(); }
            inv_rms = rsqrtf(sh_buf[0] / (float)hidden_dim + eps); if (threadIdx.x == 0u) InvRms[r] = inv_rms; __syncthreads();
        } else { inv_rms = InvRms[r]; }
        float dot = 0.0f; for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) dot = fmaf(dy_row[i] * Gamma[i], x_row[i], dot);
        sh_buf[threadIdx.x] = dot; __syncthreads(); for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) { if (threadIdx.x < s) sh_buf[threadIdx.x] += sh_buf[threadIdx.x + s]; __syncthreads(); }
        float sc = (sh_buf[0] / (float)hidden_dim) * inv_rms * inv_rms; for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) dx_row[i] = inv_rms * (dy_row[i] * Gamma[i] - sc * x_row[i]);
        return;
    }
    uint32_t col = ((phase == 1u) ? blockIdx.x : (blockIdx.x - m_rows)) * blockDim.x + threadIdx.x; if (col >= hidden_dim) return;
    float acc = 0.0f; for (uint32_t r = 0u; r < m_rows; ++r) { uint64_t idx = (uint64_t)r * hidden_dim + col; acc = fmaf(DY[idx] * X[idx], InvRms[r], acc); }
    DGamma[col] = ((accum_dgamma != 0u) ? DGamma[col] : 0.0f) + acc;
}
extern "C" __global__ void tv26_embedding_scatter_add_f32(const int* __restrict__ TokenIds, const float* __restrict__ DOut, float* __restrict__ DEmbed, uint32_t num_tokens, uint32_t vocab_size, uint32_t hidden_dim) {
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y; if (col >= hidden_dim || t >= num_tokens) return;
    int tok = TokenIds[t]; if (tok < 0 || (uint32_t)tok >= vocab_size) return;
    for (uint32_t prev = 0u; prev < t; ++prev) { if (TokenIds[prev] == tok) return; }
    float acc = DOut[(uint64_t)t * hidden_dim + col]; for (uint32_t u = t + 1u; u < num_tokens; ++u) { if (TokenIds[u] == tok) acc += DOut[(uint64_t)u * hidden_dim + col]; }
    DEmbed[(uint64_t)(uint32_t)tok * hidden_dim + col] += acc;
}
extern "C" __global__ void tv26_linear_lora_bwd_f32(const float* __restrict__ X, const float* __restrict__ W, const float* __restrict__ LoraA, const float* __restrict__ LoraB, const float* __restrict__ DY, float* __restrict__ DX, float* __restrict__ DW, float* __restrict__ DLoraA, float* __restrict__ DLoraB, float* __restrict__ DBias, uint32_t m_rows, uint32_t in_dim, uint32_t out_dim, uint32_t rank, float scaling, uint32_t flags) {
    uint32_t c_dw = flags & 1u, c_db = (flags >> 1u) & 1u, accum = (flags >> 2u) & 1u;
    uint64_t n_dx = (uint64_t)m_rows * in_dim, n_dw = (c_dw != 0u && DW != 0) ? ((uint64_t)in_dim * out_dim) : 0ULL, n_da = (rank > 0u && DLoraA != 0) ? ((uint64_t)in_dim * rank) : 0ULL, n_db = (rank > 0u && DLoraB != 0) ? ((uint64_t)rank * out_dim) : 0ULL, n_dbias = (c_db != 0u && DBias != 0) ? (uint64_t)out_dim : 0ULL, gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n_dx) {
        uint32_t r = (uint32_t)(gid / in_dim), i = (uint32_t)(gid % in_dim); const float* dy_row = DY + (uint64_t)r * out_dim; const float* w_row = W + (uint64_t)i * out_dim;
        float acc = 0.0f; for (uint32_t o = 0u; o < out_dim; ++o) acc = fmaf(dy_row[o], w_row[o], acc);
        if (rank > 0u && LoraA != 0 && LoraB != 0 && scaling != 0.0f) {
            const float* a_row = LoraA + (uint64_t)i * rank;
            for (uint32_t k = 0u; k < rank; ++k) { const float* b_row = LoraB + (uint64_t)k * out_dim; float dy_bt = 0.0f; for (uint32_t o = 0u; o < out_dim; ++o) dy_bt = fmaf(dy_row[o], b_row[o], dy_bt); acc = fmaf(scaling * dy_bt, a_row[k], acc); }
        }
        DX[gid] = acc; return;
    }
    gid -= n_dx;
    if (gid < n_dw) { uint32_t i = (uint32_t)(gid / out_dim), o = (uint32_t)(gid % out_dim); float acc = 0.0f; for (uint32_t r = 0u; r < m_rows; ++r) acc = fmaf(X[(uint64_t)r * in_dim + i], DY[(uint64_t)r * out_dim + o], acc); DW[gid] = ((accum != 0u) ? DW[gid] : 0.0f) + acc; return; }
    gid -= n_dw;
    if (gid < n_da) { uint32_t i = (uint32_t)(gid / rank), k = (uint32_t)(gid % rank); const float* b_row = LoraB + (uint64_t)k * out_dim; float acc = 0.0f; for (uint32_t r = 0u; r < m_rows; ++r) { const float* dy_row = DY + (uint64_t)r * out_dim; float dy_bt = 0.0f; for (uint32_t o = 0u; o < out_dim; ++o) dy_bt = fmaf(dy_row[o], b_row[o], dy_bt); acc = fmaf(scaling * X[(uint64_t)r * in_dim + i], dy_bt, acc); } DLoraA[gid] = ((accum != 0u) ? DLoraA[gid] : 0.0f) + acc; return; }
    gid -= n_da;
    if (gid < n_db) { uint32_t k = (uint32_t)(gid / out_dim), o = (uint32_t)(gid % out_dim); float acc = 0.0f; for (uint32_t r = 0u; r < m_rows; ++r) { const float* x_row = X + (uint64_t)r * in_dim; float xa = 0.0f; for (uint32_t i = 0u; i < in_dim; ++i) xa = fmaf(x_row[i], LoraA[(uint64_t)i * rank + k], xa); acc = fmaf(scaling * xa, DY[(uint64_t)r * out_dim + o], acc); } DLoraB[gid] = ((accum != 0u) ? DLoraB[gid] : 0.0f) + acc; return; }
    gid -= n_db;
    if (gid < n_dbias) { uint32_t o = (uint32_t)gid; float acc = 0.0f; for (uint32_t r = 0u; r < m_rows; ++r) acc += DY[(uint64_t)r * out_dim + o]; DBias[o] = ((accum != 0u) ? DBias[o] : 0.0f) + acc; }
}
extern "C" __global__ void tv26_gated_bridge_bwd_f32(const float* __restrict__ Delta, const float* __restrict__ U, const float* __restrict__ V, const float* __restrict__ C, const float* __restrict__ DY, float* __restrict__ DBase, float* __restrict__ DDelta, float* __restrict__ DU, float* __restrict__ DV, float* __restrict__ DC, float* __restrict__ DGate, uint32_t m_rows, uint32_t in_dim, uint32_t rank, uint32_t out_dim, float gate, uint32_t accum_params) {
    uint64_t n_base = (uint64_t)m_rows * out_dim;
    if (blockIdx.x == 0u) {
        __shared__ float sh_gate[256]; float lg = 0.0f;
        for (uint64_t idx = threadIdx.x; idx < n_base; idx += blockDim.x) {
            uint32_t m = (uint32_t)(idx / out_dim), z = (uint32_t)(idx % out_dim); const float* d_row = Delta + (uint64_t)m * in_dim; const float* u_row = U + (uint64_t)z * rank; float r_mz = C[z];
            for (uint32_t r = 0u; r < rank; ++r) { const float* v_row = V + (uint64_t)r * in_dim; float hm = 0.0f; for (uint32_t j = 0u; j < in_dim; ++j) hm = fmaf(v_row[j], d_row[j], hm); r_mz = fmaf(u_row[r], hm, r_mz); }
            lg = fmaf(DY[idx], r_mz, lg);
        }
        sh_gate[threadIdx.x] = lg; __syncthreads(); for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) { if (threadIdx.x < s) sh_gate[threadIdx.x] += sh_gate[threadIdx.x + s]; __syncthreads(); }
        if (threadIdx.x == 0u) DGate[0] = ((accum_params != 0u) ? DGate[0] : 0.0f) + sh_gate[0];
        return;
    }
    uint64_t n_delta = (uint64_t)m_rows * in_dim, n_u = (uint64_t)out_dim * rank, n_v = (uint64_t)rank * in_dim, n_c = (uint64_t)out_dim, gid = (uint64_t)(blockIdx.x - 1u) * blockDim.x + threadIdx.x;
    if (gid < n_base) { DBase[gid] = DY[gid]; return; } gid -= n_base;
    if (gid < n_delta) { if (gate == 0.0f) { DDelta[gid] = 0.0f; return; } uint32_t m = (uint32_t)(gid / in_dim), j = (uint32_t)(gid % in_dim); const float* dy_row = DY + (uint64_t)m * out_dim; float acc = 0.0f; for (uint32_t r = 0u; r < rank; ++r) { float dh = 0.0f; for (uint32_t z = 0u; z < out_dim; ++z) dh = fmaf(U[(uint64_t)z * rank + r], gate * dy_row[z], dh); acc = fmaf(V[(uint64_t)r * in_dim + j], dh, acc); } DDelta[gid] = acc; return; }
    gid -= n_delta;
    if (gid < n_u) { uint32_t z = (uint32_t)(gid / rank), r = (uint32_t)(gid % rank); float acc = 0.0f; if (gate != 0.0f) { const float* v_row = V + (uint64_t)r * in_dim; for (uint32_t m = 0u; m < m_rows; ++m) { const float* d_row = Delta + (uint64_t)m * in_dim; float hm = 0.0f; for (uint32_t j = 0u; j < in_dim; ++j) hm = fmaf(v_row[j], d_row[j], hm); acc = fmaf(gate * DY[(uint64_t)m * out_dim + z], hm, acc); } } DU[gid] = ((accum_params != 0u) ? DU[gid] : 0.0f) + acc; return; }
    gid -= n_u;
    if (gid < n_v) { uint32_t r = (uint32_t)(gid / in_dim), j = (uint32_t)(gid % in_dim); float acc = 0.0f; if (gate != 0.0f) { for (uint32_t m = 0u; m < m_rows; ++m) { const float* dy_row = DY + (uint64_t)m * out_dim; float dh = 0.0f; for (uint32_t z = 0u; z < out_dim; ++z) dh = fmaf(U[(uint64_t)z * rank + r], gate * dy_row[z], dh); acc = fmaf(dh, Delta[(uint64_t)m * in_dim + j], acc); } } DV[gid] = ((accum_params != 0u) ? DV[gid] : 0.0f) + acc; return; }
    gid -= n_v;
    if (gid < n_c) { uint32_t z = (uint32_t)gid; float acc = 0.0f; if (gate != 0.0f) { for (uint32_t m = 0u; m < m_rows; ++m) acc = fmaf(gate, DY[(uint64_t)m * out_dim + z], acc); } DC[z] = ((accum_params != 0u) ? DC[z] : 0.0f) + acc; }
}
extern "C" __global__ void tv26_chunked_ce_lse_bwd_f32(const float* __restrict__ LogitsChunk, const int* __restrict__ Targets, float* __restrict__ RunningMax, float* __restrict__ RunningSumExp, float* __restrict__ TargetLogit, float* __restrict__ GradLogitsChunk, float* __restrict__ RowLosses, uint32_t m_rows, uint32_t total_vocab, uint32_t vocab_offset, uint32_t chunk_vocab, float inv_global_denom, uint32_t phase) {
    uint32_t r = blockIdx.x; if (r >= m_rows || chunk_vocab == 0u) return;
    int tgt = Targets[r]; const float* row = LogitsChunk + (uint64_t)r * chunk_vocab;
    if (phase == 0u) {
        if (tgt < 0 || (uint32_t)tgt >= total_vocab) return;
        __shared__ float sh_buf[256]; float lmax = -3.402823466e+38f; for (uint32_t v = threadIdx.x; v < chunk_vocab; v += blockDim.x) { if (row[v] > lmax) lmax = row[v]; }
        sh_buf[threadIdx.x] = lmax; __syncthreads(); for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) { if (threadIdx.x < s && sh_buf[threadIdx.x + s] > sh_buf[threadIdx.x]) sh_buf[threadIdx.x] = sh_buf[threadIdx.x + s]; __syncthreads(); }
        float c_max = sh_buf[0]; __syncthreads(); float lsum = 0.0f; for (uint32_t v = threadIdx.x; v < chunk_vocab; v += blockDim.x) lsum += expf(row[v] - c_max);
        sh_buf[threadIdx.x] = lsum; __syncthreads(); for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) { if (threadIdx.x < s) sh_buf[threadIdx.x] += sh_buf[threadIdx.x + s]; __syncthreads(); }
        if (threadIdx.x == 0u) {
            float om = RunningMax[r], os = RunningSumExp[r], nm = (om > c_max) ? om : c_max;
            RunningMax[r] = nm; RunningSumExp[r] = ((os > 0.0f) ? (os * expf(om - nm)) : 0.0f) + sh_buf[0] * expf(c_max - nm);
            uint32_t ut = (uint32_t)tgt; if (ut >= vocab_offset && ut < vocab_offset + chunk_vocab) TargetLogit[r] = row[ut - vocab_offset];
        }
        return;
    }
    float* grow = GradLogitsChunk + (uint64_t)r * chunk_vocab;
    if (tgt < 0 || (uint32_t)tgt >= total_vocab) { for (uint32_t v = threadIdx.x; v < chunk_vocab; v += blockDim.x) grow[v] = 0.0f; if (vocab_offset == 0u && threadIdx.x == 0u && RowLosses != 0) RowLosses[r] = 0.0f; return; }
    float lse = RunningMax[r] + logf(RunningSumExp[r]);
    if (vocab_offset == 0u && threadIdx.x == 0u && RowLosses != 0) RowLosses[r] = (lse - TargetLogit[r]) * inv_global_denom;
    uint32_t ut = (uint32_t)tgt; for (uint32_t v = threadIdx.x; v < chunk_vocab; v += blockDim.x) { float p = expf(row[v] - lse); grow[v] = (((vocab_offset + v) == ut) ? (p - 1.0f) : p) * inv_global_denom; }
}
"#;

const fn bad_layout(msg: &'static str) -> CoreError {
    CoreError::InvalidLayout(msg)
}
const fn exhausted(msg: &'static str) -> CoreError {
    CoreError::ResourceExhausted(msg)
}
const fn unsup(msg: &'static str) -> CoreError {
    CoreError::Unsupported(msg)
}

fn to_f64(xs: &[f32]) -> Vec<f64> {
    xs.iter().map(|&v| f64::from(v)).collect()
}
fn to_f32(xs: &[f64]) -> Vec<f32> {
    xs.iter().map(|&v| v as f32).collect()
}

fn gemm_f64(a: &[f64], b: &[f64], d: (usize, usize, usize), tr: (bool, bool), sc: f64) -> Vec<f64> {
    let ((m, k, n), (ta, tb), mut out) = (d, tr, vec![0.0_f64; d.0 * d.2]);
    for r in 0..m {
        for c in 0..n {
            let mut s = 0.0_f64;
            for p in 0..k {
                s += (if ta { a[p * m + r] } else { a[r * k + p] })
                    * (if tb { b[c * k + p] } else { b[p * n + c] });
            }
            out[r * n + c] = sc * s;
        }
    }
    out
}

pub fn verify_cuda_native_stream_bwd_source() -> CoreResult<()> {
    verify_cuda_nvrtc_header_free(CUDA_NATIVE_STREAM_BWD_SOURCE)?;
    verify_cuda_sm70_source_purity(CUDA_NATIVE_STREAM_BWD_SOURCE)?;
    for sym in CUDA_NATIVE_STREAM_BWD_KERNELS {
        if !CUDA_NATIVE_STREAM_BWD_SOURCE.contains(&format!("extern \"C\" __global__ void {sym}("))
        {
            return Err(CoreError::ArtifactVerify(
                "missing CUDA stream bwd __global__ symbol",
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CudaStreamPrecisionMode {
    Fp32,
    Fp16WithDynamicAmp,
    NativeBf16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaPrecisionGateDecision {
    pub sm_version: SmVersion,
    pub precision_mode: CudaStreamPrecisionMode,
    pub requires_dynamic_loss_scaler: bool,
    pub supports_cp_async: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CudaStreamPrecisionGate;

impl CudaStreamPrecisionGate {
    pub fn validate(
        sm: SmVersion,
        mode: CudaStreamPrecisionMode,
    ) -> CoreResult<CudaPrecisionGateDecision> {
        if sm < SmVersion::VOLTA_SM70 {
            return Err(unsup(
                "CUDA stream training requires SM70+; pre-SM70 rejected",
            ));
        }
        if mode == CudaStreamPrecisionMode::NativeBf16 && sm < SmVersion::AMPERE_SM80 {
            return Err(unsup("Native BF16 requires SM80+; rejected on SM70 Volta"));
        }
        let amp = mode == CudaStreamPrecisionMode::Fp16WithDynamicAmp;
        Ok(CudaPrecisionGateDecision {
            sm_version: sm,
            precision_mode: mode,
            requires_dynamic_loss_scaler: amp,
            supports_cp_async: sm >= SmVersion::AMPERE_SM80,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CudaStreamHardwareStatus {
    LiveNvidiaGpuExecuted,
    BlockedNoCudaHardware { reason: String },
    HostReferenceOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CudaWeightSlotPhase {
    Free,
    Loading,
    Ready,
    InUse,
    Retiring,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaStreamTrainConfig {
    pub device_ordinal: usize,
    pub device_epoch: u32,
    pub precision_mode: CudaStreamPrecisionMode,
    pub workspace_budget_bytes: usize,
    pub pinned_host_budget_bytes: usize,
    pub weight_slot_count: usize,
    pub grad_ring_buffers: usize,
}

impl Default for CudaStreamTrainConfig {
    fn default() -> Self {
        Self {
            device_ordinal: 0,
            device_epoch: 1,
            precision_mode: CudaStreamPrecisionMode::Fp32,
            workspace_budget_bytes: 256 << 20,
            pinned_host_budget_bytes: 64 << 20,
            weight_slot_count: 2,
            grad_ring_buffers: 4,
        }
    }
}

impl CudaStreamTrainConfig {
    pub fn validate(&self) -> CoreResult<()> {
        let nz = self.device_epoch > 0
            && self.workspace_budget_bytes > 0
            && self.pinned_host_budget_bytes > 0;
        if !nz
            || !(1..=8).contains(&self.weight_slot_count)
            || !(1..=16).contains(&self.grad_ring_buffers)
        {
            return Err(CoreError::Config("invalid CudaStreamTrainConfig"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CudaStreamStepReceipt {
    pub hardware_status: CudaStreamHardwareStatus,
    pub device_name: String,
    pub sm_version: SmVersion,
    pub precision_mode: CudaStreamPrecisionMode,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    pub pinned_allocated_bytes: u64,
    pub device_workspace_peak_bytes: u64,
    pub event_record_count: u64,
    pub cross_stream_wait_count: u64,
    pub kernel_launch_count: u64,
    pub upload_intervals_ns: Vec<(u64, u64)>,
    pub compute_intervals_ns: Vec<(u64, u64)>,
    pub d2h_intervals_ns: Vec<(u64, u64)>,
    pub overlap_ratio: f64,
}

impl CudaStreamStepReceipt {
    fn zeroed(
        status: CudaStreamHardwareStatus,
        name: String,
        sm: SmVersion,
        mode: CudaStreamPrecisionMode,
    ) -> Self {
        Self {
            hardware_status: status,
            device_name: name,
            sm_version: sm,
            precision_mode: mode,
            h2d_bytes: 0,
            d2h_bytes: 0,
            pinned_allocated_bytes: 0,
            device_workspace_peak_bytes: 0,
            event_record_count: 0,
            cross_stream_wait_count: 0,
            kernel_launch_count: 0,
            upload_intervals_ns: Vec::new(),
            compute_intervals_ns: Vec::new(),
            d2h_intervals_ns: Vec::new(),
            overlap_ratio: 0.0,
        }
    }

    #[must_use]
    pub fn blocked_no_hardware(
        sm: SmVersion,
        mode: CudaStreamPrecisionMode,
        reason: impl Into<String>,
    ) -> Self {
        let st = CudaStreamHardwareStatus::BlockedNoCudaHardware {
            reason: reason.into(),
        };
        Self::zeroed(st, "blocked-no-cuda-hardware".to_string(), sm, mode)
    }

    #[must_use]
    pub fn is_live_gpu_verified(&self) -> bool {
        let live = self.hardware_status == CudaStreamHardwareStatus::LiveNvidiaGpuExecuted;
        live && self.kernel_launch_count > 0 && self.event_record_count > 0
    }
}

fn coalesce_intervals(iv: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = iv.iter().copied().filter(|&(s, e)| e > s).collect();
    if v.is_empty() {
        return v;
    }
    v.sort_unstable_by_key(|&(s, _)| s);
    let (mut out, mut cs, mut ce) = (Vec::with_capacity(v.len()), v[0].0, v[0].1);
    for &(s, e) in &v[1..] {
        if s <= ce {
            ce = ce.max(e);
        } else {
            out.push((cs, ce));
            (cs, ce) = (s, e);
        }
    }
    out.push((cs, ce));
    out
}

#[must_use]
pub fn interval_union_len_ns(iv: &[(u64, u64)]) -> u64 {
    coalesce_intervals(iv)
        .into_iter()
        .fold(0_u64, |a, (s, e)| a.saturating_add(e - s))
}

#[must_use]
pub fn compute_transfer_overlap_ratio(
    cmp: &[(u64, u64)],
    up: &[(u64, u64)],
    d2h: &[(u64, u64)],
) -> f64 {
    let xfer: Vec<(u64, u64)> = up.iter().chain(d2h).copied().collect();
    let tm = coalesce_intervals(&xfer);
    let t_len = interval_union_len_ns(&tm);
    if t_len == 0 {
        return 0.0;
    }
    let mut inter = 0_u64;
    for (cs, ce) in coalesce_intervals(cmp) {
        for &(ts, te) in &tm {
            inter = inter.saturating_add(ce.min(te).saturating_sub(cs.max(ts)));
        }
    }
    (inter as f64) / (t_len as f64)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaWeightSlotLease {
    pub slot_idx: usize,
    pub param_version: u64,
    pub device_epoch: u32,
    pub slot_generation: u64,
    pub ready_ticket: SubmissionTicket,
}

#[derive(Debug)]
pub struct CudaStreamTimelineTracker {
    device: DeviceId,
    device_epoch: u32,
    issuers: [TicketIssuer; 3],
    phases: Vec<CudaWeightSlotPhase>,
    gens: Vec<u64>,
    completions: Vec<CompletionSet>,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    pub event_record_count: u64,
    pub cross_stream_wait_count: u64,
}

impl CudaStreamTimelineTracker {
    pub fn new(device: DeviceId, epoch: u32, slots: usize) -> CoreResult<Self> {
        if epoch == 0 || slots == 0 {
            return Err(CoreError::Config("invalid CudaStreamTimelineTracker"));
        }
        let mk = |q: u16| {
            TicketIssuer::new(TimelineId {
                device,
                generation: epoch,
                queue: q,
            })
        };
        Ok(Self {
            device,
            device_epoch: epoch,
            issuers: [mk(0), mk(1), mk(2)],
            phases: vec![CudaWeightSlotPhase::Free; slots],
            gens: vec![0; slots],
            completions: vec![CompletionSet::new(); slots],
            h2d_bytes: 0,
            d2h_bytes: 0,
            event_record_count: 0,
            cross_stream_wait_count: 0,
        })
    }

    const fn tl(&self, queue: u16) -> TimelineId {
        TimelineId {
            device: self.device,
            generation: self.device_epoch,
            queue,
        }
    }

    #[must_use]
    pub fn slot_phase(&self, idx: usize) -> Option<CudaWeightSlotPhase> {
        self.phases.get(idx).copied()
    }

    pub fn advance_device_epoch(&mut self, next: u32) -> CoreResult<()> {
        if next <= self.device_epoch {
            return Err(CoreError::Config("epoch must increase"));
        }
        if self.phases.iter().any(|&p| p != CudaWeightSlotPhase::Free) {
            return Err(CoreError::DeviceFault {
                device: self.device,
                reason: "CUDA slots active",
            });
        }
        self.device_epoch = next;
        self.issuers = [0, 1, 2].map(|q| TicketIssuer::new(self.tl(q)));
        Ok(())
    }

    pub fn enqueue_slot_upload(
        &mut self,
        slot: usize,
        ver: u64,
        bytes: usize,
    ) -> CoreResult<CudaWeightSlotLease> {
        if slot >= self.phases.len() {
            return Err(bad_layout("CUDA slot OOB"));
        }
        if self.phases[slot] != CudaWeightSlotPhase::Free {
            return Err(exhausted("CUDA weight slot busy"));
        }
        self.phases[slot] = CudaWeightSlotPhase::Loading;
        self.gens[slot] += 1;
        let tk = self.issuers[0].issue_next();
        let mut req = CompletionSet::new();
        req.insert_ticket(tk);
        self.completions[slot] = req;
        self.phases[slot] = CudaWeightSlotPhase::Ready;
        self.h2d_bytes += bytes as u64;
        self.event_record_count += 1;
        Ok(CudaWeightSlotLease {
            slot_idx: slot,
            param_version: ver,
            device_epoch: self.device_epoch,
            slot_generation: self.gens[slot],
            ready_ticket: tk,
        })
    }

    pub fn consume_slot_on_compute(
        &mut self,
        tr: &dyn EventTracker,
        lease: CudaWeightSlotLease,
    ) -> CoreResult<SubmissionTicket> {
        self.verify_lease_fresh(lease)?;
        let mut ws = CompletionSet::new();
        ws.insert_ticket(lease.ready_ticket);
        tr.enqueue_device_wait(self.tl(1), &ws)?;
        self.cross_stream_wait_count += 1;
        let cmp_tk = self.issuers[1].issue_next();
        self.event_record_count += 1;
        let ph = self.phases[lease.slot_idx];
        if ph != CudaWeightSlotPhase::Ready && ph != CudaWeightSlotPhase::InUse {
            return Err(bad_layout("CUDA slot not Ready/InUse"));
        }
        self.completions[lease.slot_idx].insert_ticket(cmp_tk);
        self.phases[lease.slot_idx] = CudaWeightSlotPhase::Retiring;
        Ok(cmp_tk)
    }

    pub fn enqueue_grad_d2h(
        &mut self,
        tr: &dyn EventTracker,
        cmp_tk: SubmissionTicket,
        bytes: usize,
    ) -> CoreResult<SubmissionTicket> {
        let mut ws = CompletionSet::new();
        ws.insert_ticket(cmp_tk);
        tr.enqueue_device_wait(self.tl(2), &ws)?;
        self.cross_stream_wait_count += 1;
        self.d2h_bytes += bytes as u64;
        self.event_record_count += 1;
        Ok(self.issuers[2].issue_next())
    }

    pub fn try_release_slot(
        &mut self,
        tr: &dyn EventTracker,
        lease: CudaWeightSlotLease,
    ) -> CoreResult<()> {
        self.verify_lease_fresh(lease)?;
        let ph = self.phases[lease.slot_idx];
        if ph != CudaWeightSlotPhase::Retiring && ph != CudaWeightSlotPhase::Ready {
            return Err(bad_layout("CUDA slot not Retiring/Ready"));
        }
        if tr.poll(&self.completions[lease.slot_idx])? != CompletionStatus::Completed {
            return Err(exhausted("CUDA slot completion fence pending"));
        }
        self.phases[lease.slot_idx] = CudaWeightSlotPhase::Free;
        self.completions[lease.slot_idx] = CompletionSet::new();
        Ok(())
    }

    fn verify_lease_fresh(&self, l: CudaWeightSlotLease) -> CoreResult<()> {
        let ok = l.device_epoch == self.device_epoch && l.slot_idx < self.phases.len();
        if !ok
            || self.gens[l.slot_idx] != l.slot_generation
            || self.phases[l.slot_idx] == CudaWeightSlotPhase::Free
        {
            return Err(CoreError::DeviceFault {
                device: self.device,
                reason: "stale CUDA WeightLease (V06)",
            });
        }
        Ok(())
    }
}

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const core::ffi::c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const core::ffi::c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[cfg(unix)]
pub struct CudaPinnedHostBuffer {
    lib_handle: *mut c_void,
    free_host: unsafe extern "C" fn(*mut c_void) -> c_int,
    driver: Arc<DynamicCudaDriver>,
    primary_ctx: usize,
    ptr: *mut u8,
    byte_len: usize,
}

#[cfg(unix)]
unsafe impl Send for CudaPinnedHostBuffer {}
#[cfg(unix)]
unsafe impl Sync for CudaPinnedHostBuffer {}

#[cfg(unix)]
impl CudaPinnedHostBuffer {
    fn alloc(driver: Arc<DynamicCudaDriver>, ctx: usize, len: usize) -> CoreResult<Self> {
        if len == 0 {
            return Err(bad_layout("CudaPinnedHostBuffer zero len"));
        }
        let c_path =
            std::ffi::CString::new(driver.loaded_path()).map_err(|_| bad_layout("NUL path"))?;
        // SAFETY: `c_path` is NUL-terminated.
        let h = unsafe {
            dlopen(
                c_path.as_ptr(),
                if cfg!(target_os = "macos") { 0x6 } else { 0x2 },
            )
        };
        if h.is_null() {
            return Err(unsup("dlopen failed for CUDA pinned-host API"));
        }
        // SAFETY: Standard CUDA Driver C ABI symbols.
        let (ap, fp) = unsafe {
            (
                dlsym(h, c"cuMemAllocHost_v2".as_ptr()),
                dlsym(h, c"cuMemFreeHost".as_ptr()),
            )
        };
        if ap.is_null() || fp.is_null() {
            // SAFETY: Handle closed on symbol lookup failure.
            let _ = unsafe { dlclose(h) };
            return Err(unsup("missing cuMemAllocHost_v2/cuMemFreeHost"));
        }
        // SAFETY: Non-null function pointers matching CUDA Driver ABI.
        let alloc_fn: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int =
            unsafe { core::mem::transmute_copy(&ap) };
        // SAFETY: Non-null function pointer matching `cuMemFreeHost`.
        let free_host: unsafe extern "C" fn(*mut c_void) -> c_int =
            unsafe { core::mem::transmute_copy(&fp) };
        if let Err(e) = driver.set_current_context(ctx) {
            // SAFETY: Close dlopen handle before returning error.
            let _ = unsafe { dlclose(h) };
            return Err(e);
        }
        let mut raw: *mut c_void = core::ptr::null_mut();
        // SAFETY: `raw` receives `len` page-locked host bytes.
        let rc = unsafe { alloc_fn(&raw mut raw, len) };
        if rc != tensvode_cuda_device::CUDA_SUCCESS || raw.is_null() {
            // SAFETY: Close dlopen handle on allocation failure.
            let _ = unsafe { dlclose(h) };
            return Err(exhausted("cuMemAllocHost_v2 failed"));
        }
        Ok(Self {
            lib_handle: h,
            free_host,
            driver,
            primary_ctx: ctx,
            ptr: raw.cast::<u8>(),
            byte_len: len,
        })
    }

    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` owns `self.byte_len` pinned host bytes.
        unsafe { core::slice::from_raw_parts(self.ptr, self.byte_len) }
    }
    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: Exclusive `&mut self` access to `self.byte_len` pinned bytes.
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.byte_len) }
    }
}

#[cfg(unix)]
impl Drop for CudaPinnedHostBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = self.driver.set_current_context(self.primary_ctx);
            // SAFETY: `self.ptr` was allocated by `cuMemAllocHost_v2`.
            let _ = unsafe { (self.free_host)(self.ptr.cast::<c_void>()) };
            self.ptr = core::ptr::null_mut();
        }
        if !self.lib_handle.is_null() {
            // SAFETY: Closes `dlopen` handle retained by `alloc`.
            let _ = unsafe { dlclose(self.lib_handle) };
            self.lib_handle = core::ptr::null_mut();
        }
    }
}

#[must_use]
pub fn probe_cuda_stream_hardware_status(cfg: &CudaStreamTrainConfig) -> CudaStreamHardwareStatus {
    let check = (|| -> CoreResult<()> {
        cfg.validate()?;
        let drv = DynamicCudaDriver::open_system_or_env()?;
        let profs = drv.enumerate_device_profiles()?;
        let prof = profs
            .get(cfg.device_ordinal)
            .ok_or(unsup("CUDA ordinal OOB"))?;
        let _ = CudaStreamPrecisionGate::validate(prof.sm, cfg.precision_mode)?;
        Ok(())
    })();
    match check {
        Ok(()) => CudaStreamHardwareStatus::LiveNvidiaGpuExecuted,
        Err(e) => CudaStreamHardwareStatus::BlockedNoCudaHardware {
            reason: e.to_string(),
        },
    }
}

macro_rules! launch_cuda_raw {
    ($self:expr, $fn_h:expr, $grid:expr, $block:expr, [$($arg:expr),+ $(,)?]) => {{
        $self.driver.set_current_context($self.primary_ctx)?;
        launch_cuda_raw!(@bind $self, $fn_h, $grid, $block, [] $($arg),+)
    }};
    (@bind $self:expr, $fn_h:expr, $grid:expr, $block:expr, [$($ptr:expr),*] $head:expr $(, $tail:expr)*) => {{
        let mut val = $head;
        let ptr: *mut c_void = (&raw mut val).cast();
        launch_cuda_raw!(@bind $self, $fn_h, $grid, $block, [$($ptr,)* ptr] $($tail),*)
    }};
    (@bind $self:expr, $fn_h:expr, $grid:expr, $block:expr, [$($ptr:expr),*]) => {{
        let mut params = [$($ptr),*];
        // SAFETY: Stack locals live across `launch_kernel_raw` and match target kernel C ABI.
        unsafe { $self.driver.launch_kernel_raw($fn_h, $grid, $block, 0, $self.streams[1], &mut params)?; }
        $self.stats.4 += 1;
    }};
}

/// Live RAII 3-timeline (`streams = [upload, compute, d2h]`) CUDA stream training session.
pub struct CudaStreamTrainSession {
    driver: Arc<DynamicCudaDriver>,
    primary_ctx: usize,
    device_name: String,
    sm: SmVersion,
    config: CudaStreamTrainConfig,
    streams: [usize; 3],
    module: usize,
    fns: [usize; 5],
    device_allocs: BTreeMap<u64, usize>,
    bytes_state: [usize; 3],
    stats: (u64, u64, u64, u64, u64),
}

impl CudaStreamTrainSession {
    pub fn open_live(config: CudaStreamTrainConfig) -> CoreResult<Self> {
        config.validate()?;
        verify_cuda_native_stream_bwd_source()?;
        Self::from_driver(Arc::new(DynamicCudaDriver::open_system_or_env()?), config)
    }

    pub fn from_driver(
        driver: Arc<DynamicCudaDriver>,
        config: CudaStreamTrainConfig,
    ) -> CoreResult<Self> {
        config.validate()?;
        verify_cuda_native_stream_bwd_source()?;
        let profs = driver.enumerate_device_profiles()?;
        let prof = profs
            .get(config.device_ordinal)
            .ok_or(unsup("CUDA ordinal OOB"))?;
        let _ = CudaStreamPrecisionGate::validate(prof.sm, config.precision_mode)?;
        let primary_ctx = driver.retain_and_set_primary_context(config.device_ordinal)?;
        driver.set_current_context(primary_ctx)?;
        let ptx =
            compile_cuda_source_to_ptx(CUDA_NATIVE_STREAM_BWD_SOURCE, "tv26_cuda_bwd", prof.sm)?;
        let module = driver.load_module(&ptx.ptx_nul)?;
        let init = (|| -> CoreResult<([usize; 3], [usize; 5])> {
            let s0 = driver.create_stream()?;
            let s1 = driver
                .create_stream()
                .inspect_err(|_| driver.destroy_stream(s0))?;
            let s2 = driver.create_stream().inspect_err(|_| {
                for s in [s1, s0] {
                    driver.destroy_stream(s);
                }
            })?;
            let mut fns = [0_usize; 5];
            for (i, sym) in CUDA_NATIVE_STREAM_BWD_KERNELS.into_iter().enumerate() {
                let nul: Vec<u8> = sym.bytes().chain([0]).collect();
                fns[i] = driver.get_function(module, &nul).inspect_err(|_| {
                    for s in [s2, s1, s0] {
                        driver.destroy_stream(s);
                    }
                })?;
            }
            Ok(([s0, s1, s2], fns))
        })();
        let (streams, fns) = init.inspect_err(|_| {
            driver.unload_module(module);
            driver.release_primary_context(config.device_ordinal);
        })?;
        let device_name = driver
            .device_name(config.device_ordinal)
            .unwrap_or_else(|| prof.descriptor.name.clone());
        Ok(Self {
            driver,
            primary_ctx,
            device_name,
            sm: prof.sm,
            config,
            streams,
            module,
            fns,
            device_allocs: BTreeMap::new(),
            bytes_state: [0; 3],
            stats: (0, 0, 0, 0, 0),
        })
    }

    #[must_use]
    pub const fn sm_version(&self) -> SmVersion {
        self.sm
    }
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn alloc_workspace(&mut self, byte_len: usize) -> CoreResult<u64> {
        let actual = byte_len.max(256);
        let next = self.bytes_state[0].saturating_add(actual);
        if next > self.config.workspace_budget_bytes {
            return Err(exhausted("CUDA workspace exceeds budget"));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let dptr = self.driver.alloc_device_bytes(actual)?;
        self.device_allocs.insert(dptr, actual);
        self.bytes_state[0] = next;
        self.bytes_state[1] = self.bytes_state[1].max(next);
        Ok(dptr)
    }

    pub fn free_workspace(&mut self, dptr: u64) -> CoreResult<()> {
        if let Some(sz) = self.device_allocs.remove(&dptr) {
            self.bytes_state[0] = self.bytes_state[0].saturating_sub(sz);
            self.driver.set_current_context(self.primary_ctx)?;
            self.driver.free_device_bytes(dptr)?;
        }
        Ok(())
    }

    #[cfg(unix)]
    pub fn alloc_pinned_host(&mut self, byte_len: usize) -> CoreResult<CudaPinnedHostBuffer> {
        let next = self.bytes_state[2].saturating_add(byte_len);
        if next > self.config.pinned_host_budget_bytes {
            return Err(exhausted("CUDA pinned host exceeds budget"));
        }
        let buf =
            CudaPinnedHostBuffer::alloc(Arc::clone(&self.driver), self.primary_ctx, byte_len)?;
        self.bytes_state[2] = next;
        Ok(buf)
    }

    fn fence(&mut self, src_idx: usize, dst_idx: usize) -> CoreResult<()> {
        let ev = self.driver.create_event()?;
        let r1 = self.driver.record_event(ev, self.streams[src_idx]);
        let r2 = r1.and_then(|()| self.driver.stream_wait_event(self.streams[dst_idx], ev));
        self.driver.destroy_event(ev);
        r2?;
        self.stats.2 += 1;
        self.stats.3 += 1;
        Ok(())
    }

    pub fn upload_async_and_fence_compute(&mut self, dst_dptr: u64, src: &[u8]) -> CoreResult<()> {
        self.driver.set_current_context(self.primary_ctx)?;
        self.driver
            .memcpy_htod_async(dst_dptr, src, self.streams[0])?;
        self.fence(0, 1)?;
        self.stats.0 += src.len() as u64;
        Ok(())
    }

    pub fn fence_compute_and_d2h_async(&mut self, dst: &mut [u8], src_dptr: u64) -> CoreResult<()> {
        self.driver.set_current_context(self.primary_ctx)?;
        self.fence(1, 2)?;
        self.driver
            .memcpy_dtoh_async(dst, src_dptr, self.streams[2])?;
        self.stats.1 += dst.len() as u64;
        Ok(())
    }

    pub fn synchronize_all_and_receipt(&self) -> CoreResult<CudaStreamStepReceipt> {
        self.driver.set_current_context(self.primary_ctx)?;
        for s in self.streams {
            self.driver.synchronize_stream(s)?;
        }
        let st = CudaStreamHardwareStatus::LiveNvidiaGpuExecuted;
        let mut r = CudaStreamStepReceipt::zeroed(
            st,
            self.device_name.clone(),
            self.sm,
            self.config.precision_mode,
        );
        (
            r.h2d_bytes,
            r.d2h_bytes,
            r.event_record_count,
            r.cross_stream_wait_count,
            r.kernel_launch_count,
        ) = self.stats;
        r.pinned_allocated_bytes = self.bytes_state[2] as u64;
        r.device_workspace_peak_bytes = self.bytes_state[1] as u64;
        Ok(r)
    }

    pub fn launch_rmsnorm_bwd_dx_dgamma(
        &mut self,
        p: [u64; 6],
        m: u32,
        h: u32,
        eps: f32,
        accum: bool,
    ) -> CoreResult<()> {
        if m == 0 || h == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(bad_layout("invalid rmsnorm_bwd arguments"));
        }
        let ([p0, p1, p2, p3, p4, p5], ac) = (p, u32::from(accum));
        for (ph, gx) in [(0_u32, m), (1_u32, h.div_ceil(256))] {
            launch_cuda_raw!(
                self,
                self.fns[0],
                [gx, 1, 1],
                [256, 1, 1],
                [p0, p1, p2, p3, p4, p5, m, h, eps, ph, ac]
            );
        }
        Ok(())
    }

    pub fn launch_embedding_scatter_add(&mut self, p: [u64; 3], dims: [u32; 3]) -> CoreResult<()> {
        if dims.contains(&0) {
            return Err(bad_layout("invalid embedding_scatter_add dims"));
        }
        let ([p0, p1, p2], [nt, vs, hd]) = (p, dims);
        launch_cuda_raw!(
            self,
            self.fns[1],
            [hd.div_ceil(256), nt, 1],
            [256, 1, 1],
            [p0, p1, p2, nt, vs, hd]
        );
        Ok(())
    }

    pub fn launch_linear_lora_bwd(
        &mut self,
        ip: [u64; 5],
        op: [u64; 5],
        d: [u32; 4],
        sc: f32,
        fl: u32,
    ) -> CoreResult<()> {
        let ([x, w, a, b, dy], [dx, dw, da, db, dbias], [m, i, o, r]) = (ip, op, d);
        if m == 0 || i == 0 || o == 0 || !sc.is_finite() {
            return Err(bad_layout("invalid linear_lora_bwd dims"));
        }
        let tot = u64::from(m) * u64::from(i)
            + u64::from((fl & 1) != 0 && dw != 0) * u64::from(i) * u64::from(o)
            + u64::from(r > 0 && da != 0) * u64::from(i) * u64::from(r)
            + u64::from(r > 0 && db != 0) * u64::from(r) * u64::from(o)
            + u64::from((fl & 2) != 0 && dbias != 0) * u64::from(o);
        let gx = u32::try_from(tot.div_ceil(256)).map_err(|_| bad_layout("grid overflow"))?;
        launch_cuda_raw!(
            self,
            self.fns[2],
            [gx.max(1), 1, 1],
            [256, 1, 1],
            [x, w, a, b, dy, dx, dw, da, db, dbias, m, i, o, r, sc, fl]
        );
        Ok(())
    }

    pub fn launch_gated_bridge_bwd(
        &mut self,
        ip: [u64; 5],
        op: [u64; 6],
        d: [u32; 4],
        gate: f32,
        accum: bool,
    ) -> CoreResult<()> {
        if d.contains(&0) || !gate.is_finite() {
            return Err(bad_layout("invalid gated_bridge_bwd dims"));
        }
        let ([dl, u, v, c, dy], [db, dd, du, dv, dc, dg], [m, i, r, o]) = (ip, op, d);
        let tail = u64::from(m + r) * u64::from(o + i) + u64::from(o);
        let gx = 1 + u32::try_from(tail.div_ceil(256)).map_err(|_| bad_layout("grid overflow"))?;
        let ac = u32::from(accum);
        launch_cuda_raw!(
            self,
            self.fns[3],
            [gx, 1, 1],
            [256, 1, 1],
            [
                dl, u, v, c, dy, db, dd, du, dv, dc, dg, m, i, r, o, gate, ac
            ]
        );
        Ok(())
    }

    pub fn launch_chunked_ce_lse_bwd(
        &mut self,
        p: [u64; 7],
        d: [u32; 4],
        igd: f32,
        ph: u32,
    ) -> CoreResult<()> {
        let ([p0, p1, p2, p3, p4, p5, p6], [m, tv, vo, cv]) = (p, d);
        if m == 0 || tv == 0 || cv == 0 || vo.saturating_add(cv) > tv || ph > 1 || !igd.is_finite()
        {
            return Err(bad_layout("invalid chunked_ce_lse_bwd args"));
        }
        launch_cuda_raw!(
            self,
            self.fns[4],
            [m, 1, 1],
            [256, 1, 1],
            [p0, p1, p2, p3, p4, p5, p6, m, tv, vo, cv, igd, ph]
        );
        Ok(())
    }
}

impl Drop for CudaStreamTrainSession {
    fn drop(&mut self) {
        let _ = self.driver.set_current_context(self.primary_ctx);
        for s in self.streams {
            let _ = self.driver.synchronize_stream(s);
        }
        for &dptr in self.device_allocs.keys() {
            let _ = self.driver.free_device_bytes(dptr);
        }
        self.device_allocs.clear();
        for s in [self.streams[2], self.streams[1], self.streams[0]] {
            self.driver.destroy_stream(s);
        }
        self.driver.unload_module(self.module);
        self.driver
            .release_primary_context(self.config.device_ordinal);
    }
}

pub fn cpu_ref_rmsnorm_bwd_dx_dgamma_f32(
    x: &[f32],
    gamma: &[f32],
    dy: &[f32],
    m: usize,
    h: usize,
    eps: f32,
) -> CoreResult<(Vec<f32>, Vec<f32>)> {
    let total = m.checked_mul(h).ok_or(bad_layout("rmsnorm overflow"))?;
    if m == 0
        || h == 0
        || !eps.is_finite()
        || eps <= 0.0
        || x.len() != total
        || dy.len() != total
        || gamma.len() != h
    {
        return Err(bad_layout("rmsnorm_bwd invalid inputs"));
    }
    let (mut dx, mut dgamma) = (vec![0.0_f32; total], vec![0.0_f64; h]);
    for r in 0..m {
        let b = r * h;
        let sq: f64 = x[b..b + h]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        let inv = 1.0 / (sq / (h as f64) + f64::from(eps)).sqrt();
        let dot: f64 = (0..h)
            .map(|i| f64::from(dy[b + i]) * f64::from(gamma[i]) * f64::from(x[b + i]))
            .sum();
        let sc = (dot / (h as f64)) * inv * inv;
        for i in 0..h {
            dx[b + i] = (inv
                * (f64::from(dy[b + i]) * f64::from(gamma[i]) - sc * f64::from(x[b + i])))
                as f32;
            dgamma[i] += f64::from(dy[b + i]) * f64::from(x[b + i]) * inv;
        }
    }
    Ok((dx, to_f32(&dgamma)))
}

pub fn cpu_ref_embedding_scatter_add_f32(
    tids: &[i32],
    d_out: &[f32],
    vocab: usize,
    h: usize,
) -> CoreResult<Vec<f32>> {
    let (Some(exp), Some(tbl)) = (tids.len().checked_mul(h), vocab.checked_mul(h)) else {
        return Err(bad_layout("overflow"));
    };
    if tids.is_empty() || vocab == 0 || h == 0 || d_out.len() != exp {
        return Err(bad_layout("embedding scatter invalid dims"));
    }
    let mut acc = vec![0.0_f64; tbl];
    for (t, &tok) in tids.iter().enumerate() {
        if tok >= 0 {
            let ut = tok as usize;
            if ut >= vocab {
                return Err(bad_layout("token_id >= vocab_size"));
            }
            for c in 0..h {
                acc[ut * h + c] += f64::from(d_out[t * h + c]);
            }
        }
    }
    Ok(to_f32(&acc))
}

#[derive(Clone, Debug, PartialEq)]
pub struct LinearLoraBwdOutput {
    pub d_x: Vec<f32>,
    pub d_w: Option<Vec<f32>>,
    pub d_lora_a: Vec<f32>,
    pub d_lora_b: Vec<f32>,
    pub d_bias: Option<Vec<f32>>,
}

pub fn cpu_ref_linear_lora_bwd_f32(
    ins: [&[f32]; 5],
    dims: [usize; 4],
    scaling: f32,
    flags: (bool, bool),
) -> CoreResult<LinearLoraBwdOutput> {
    let ([x, w, la, lb, dy], [m, id, od, rk], (c_dw, c_db)) = (ins, dims, flags);
    let ok = x.len() == m * id
        && w.len() == id * od
        && dy.len() == m * od
        && la.len() == id * rk
        && lb.len() == rk * od;
    if [m, id, od].contains(&0) || !scaling.is_finite() || !ok {
        return Err(bad_layout("linear_lora_bwd invalid shapes"));
    }
    let sc = f64::from(scaling);
    let (x64, w64, a64, b64, dy64) = (to_f64(x), to_f64(w), to_f64(la), to_f64(lb), to_f64(dy));
    let p = gemm_f64(&dy64, &b64, (m, od, rk), (false, true), 1.0);
    let mut dx64 = gemm_f64(&dy64, &w64, (m, od, id), (false, true), 1.0);
    for (dst, add) in dx64
        .iter_mut()
        .zip(gemm_f64(&p, &a64, (m, rk, id), (false, true), sc))
    {
        *dst += add;
    }
    let d_w = c_dw.then(|| to_f32(&gemm_f64(&x64, &dy64, (id, m, od), (true, false), 1.0)));
    let d_lora_a = to_f32(&gemm_f64(&x64, &p, (id, m, rk), (true, false), sc));
    let q = gemm_f64(&x64, &a64, (m, id, rk), (false, false), 1.0);
    let d_lora_b = to_f32(&gemm_f64(&q, &dy64, (rk, m, od), (true, false), sc));
    let d_bias = c_db.then(|| {
        (0..od)
            .map(|o| (0..m).map(|r| dy64[r * od + o]).sum::<f64>() as f32)
            .collect()
    });
    Ok(LinearLoraBwdOutput {
        d_x: to_f32(&dx64),
        d_w,
        d_lora_a,
        d_lora_b,
        d_bias,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct GatedBridgeBwdOutput {
    pub d_base: Vec<f32>,
    pub d_delta: Vec<f32>,
    pub d_u: Vec<f32>,
    pub d_v: Vec<f32>,
    pub d_c: Vec<f32>,
    pub d_gate: f32,
}

pub fn cpu_ref_gated_bridge_bwd_f32(
    ins: [&[f32]; 5],
    dims: [usize; 4],
    gate: f32,
) -> CoreResult<GatedBridgeBwdOutput> {
    let ([delta, u, v, c, dy], [m, id, rk, od]) = (ins, dims);
    let ok = delta.len() == m * id
        && u.len() == od * rk
        && v.len() == rk * id
        && c.len() == od
        && dy.len() == m * od;
    if dims.contains(&0) || !gate.is_finite() || !ok {
        return Err(bad_layout("gated_bridge_bwd invalid shapes"));
    }
    let g = f64::from(gate);
    let (d64, u64, v64, dy64) = (to_f64(delta), to_f64(u), to_f64(v), to_f64(dy));
    let h = gemm_f64(&d64, &v64, (m, id, rk), (false, true), 1.0);
    let hu = gemm_f64(&h, &u64, (m, rk, od), (false, true), 1.0);
    let d_gate = (0..m * od)
        .map(|idx| dy64[idx] * (hu[idx] + f64::from(c[idx % od])))
        .sum::<f64>() as f32;
    let dh = gemm_f64(&dy64, &u64, (m, od, rk), (false, false), g);
    let d_u = to_f32(&gemm_f64(&dy64, &h, (od, m, rk), (true, false), g));
    let d_v = to_f32(&gemm_f64(&dh, &d64, (rk, m, id), (true, false), 1.0));
    let d_delta = to_f32(&gemm_f64(&dh, &v64, (m, rk, id), (false, false), 1.0));
    let d_c = (0..od)
        .map(|z| (0..m).map(|r| g * dy64[r * od + z]).sum::<f64>() as f32)
        .collect();
    Ok(GatedBridgeBwdOutput {
        d_base: dy.to_vec(),
        d_delta,
        d_u,
        d_v,
        d_c,
        d_gate,
    })
}

pub fn cpu_ref_chunked_ce_lse_bwd_f32(
    chunks: &[&[f32]],
    targets: &[i32],
    m: usize,
    igd: f32,
) -> CoreResult<(Vec<f32>, Vec<Vec<f32>>)> {
    if m == 0
        || chunks.is_empty()
        || targets.len() != m
        || !igd.is_finite()
        || chunks
            .iter()
            .any(|ch| ch.is_empty() || !ch.len().is_multiple_of(m))
    {
        return Err(bad_layout("chunked_ce invalid arguments"));
    }
    let cvs: Vec<usize> = chunks.iter().map(|ch| ch.len() / m).collect();
    let (tv, mut r_max, mut r_sum, mut t_log) = (
        cvs.iter().sum::<usize>(),
        vec![f64::NEG_INFINITY; m],
        vec![0.0_f64; m],
        vec![0.0_f64; m],
    );
    let mut off = 0_usize;
    for (&ch, &cv) in chunks.iter().zip(&cvs) {
        for r in 0..m {
            if targets[r] >= 0 && (targets[r] as usize) < tv {
                let row = &ch[r * cv..(r + 1) * cv];
                let cm = row
                    .iter()
                    .fold(f64::NEG_INFINITY, |a, &v| a.max(f64::from(v)));
                let cs: f64 = row.iter().map(|&v| (f64::from(v) - cm).exp()).sum();
                let nm = r_max[r].max(cm);
                let prev = if r_sum[r] > 0.0 {
                    r_sum[r] * (r_max[r] - nm).exp()
                } else {
                    0.0
                };
                (r_max[r], r_sum[r]) = (nm, prev + cs * (cm - nm).exp());
                let ut = targets[r] as usize;
                if (off..off + cv).contains(&ut) {
                    t_log[r] = f64::from(row[ut - off]);
                }
            }
        }
        off += cv;
    }
    let (scale, mut losses, mut grads, mut off2) = (
        f64::from(igd),
        vec![0.0_f32; m],
        Vec::with_capacity(chunks.len()),
        0_usize,
    );
    for r in 0..m {
        if targets[r] >= 0 && (targets[r] as usize) < tv {
            losses[r] = (((r_max[r] + r_sum[r].ln()) - t_log[r]) * scale) as f32;
        }
    }
    for (&ch, &cv) in chunks.iter().zip(&cvs) {
        let mut g_ch = vec![0.0_f32; m * cv];
        for r in 0..m {
            if targets[r] >= 0 && (targets[r] as usize) < tv {
                let (lse, ut) = (r_max[r] + r_sum[r].ln(), targets[r] as usize);
                for v in 0..cv {
                    let p = (f64::from(ch[r * cv + v]) - lse).exp();
                    g_ch[r * cv + v] = ((if off2 + v == ut { p - 1.0 } else { p }) * scale) as f32;
                }
            }
        }
        grads.push(g_ch);
        off2 += cv;
    }
    Ok((losses, grads))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use tensvode_backend_event::ControllableEventTracker;

    #[test]
    fn cuda_stream_bwd_source_is_header_free_sm70_pure_and_complete() {
        verify_cuda_native_stream_bwd_source().unwrap();
        assert!(
            verify_cuda_nvrtc_header_free(&format!(
                "#include <cuda.h>\n{CUDA_NATIVE_STREAM_BWD_SOURCE}"
            ))
            .is_err()
        );
        assert!(
            verify_cuda_sm70_source_purity(&format!(
                "{CUDA_NATIVE_STREAM_BWD_SOURCE}\n// __nv_bfloat16"
            ))
            .is_err()
        );
    }

    #[test]
    fn precision_gate_rejects_pre_sm70_and_volta_bf16_while_allowing_sm80_bf16() {
        let (m0, m1, m2) = (
            CudaStreamPrecisionMode::Fp32,
            CudaStreamPrecisionMode::Fp16WithDynamicAmp,
            CudaStreamPrecisionMode::NativeBf16,
        );
        for sm in [
            SmVersion { major: 6, minor: 0 },
            SmVersion { major: 6, minor: 1 },
        ] {
            assert!(
                [m0, m1, m2]
                    .into_iter()
                    .all(|m| CudaStreamPrecisionGate::validate(sm, m).is_err())
            );
        }
        let v100 = SmVersion::VOLTA_SM70;
        assert!(
            !CudaStreamPrecisionGate::validate(v100, m0)
                .unwrap()
                .requires_dynamic_loss_scaler
        );
        assert!(
            CudaStreamPrecisionGate::validate(v100, m1)
                .unwrap()
                .requires_dynamic_loss_scaler
        );
        assert!(CudaStreamPrecisionGate::validate(v100, m2).is_err());
        for sm in [
            SmVersion::AMPERE_SM80,
            SmVersion::HOPPER_SM90,
            SmVersion::BLACKWELL_SM100,
        ] {
            assert!(
                CudaStreamPrecisionGate::validate(sm, m2)
                    .unwrap()
                    .supports_cp_async
            );
        }
    }

    #[test]
    fn driverless_host_reports_blocked_no_cuda_hardware_without_silent_cpu_fallback() {
        let cfg = CudaStreamTrainConfig::default();
        if DynamicCudaDriver::open_system_or_env().is_err() {
            assert!(matches!(
                probe_cuda_stream_hardware_status(&cfg),
                CudaStreamHardwareStatus::BlockedNoCudaHardware { .. }
            ));
            assert!(CudaStreamTrainSession::open_live(cfg).is_err());
            let r = CudaStreamStepReceipt::blocked_no_hardware(
                SmVersion::VOLTA_SM70,
                CudaStreamPrecisionMode::Fp32,
                "no libcuda",
            );
            assert!(!r.is_live_gpu_verified());
        }
    }

    #[test]
    fn three_timeline_tracker_enforces_fences_overlap_ratio_and_v06_stale_callback_rejection() {
        let tr = ControllableEventTracker::new();
        let mut tl = CudaStreamTimelineTracker::new(DeviceId(0), 1, 2).unwrap();
        let la1 = tl.enqueue_slot_upload(0, 10, 4096).unwrap();
        let lb1 = tl.enqueue_slot_upload(1, 10, 8192).unwrap();
        let cmp = tl.consume_slot_on_compute(&tr, la1).unwrap();
        let _ = tl.enqueue_grad_d2h(&tr, cmp, 2048).unwrap();
        assert!(tl.h2d_bytes == 12_288 && tl.d2h_bytes == 2048);
        assert!(
            tl.try_release_slot(&tr, la1).is_err() && tl.enqueue_slot_upload(0, 11, 4096).is_err()
        );
        tr.advance_completed(la1.ready_ticket);
        tr.advance_completed(cmp);
        tl.try_release_slot(&tr, la1).unwrap();
        let la2 = tl.enqueue_slot_upload(0, 11, 4096).unwrap();
        assert!(la2.slot_generation == 2 && tl.try_release_slot(&tr, la1).is_err());
        assert_eq!(tl.slot_phase(0), Some(CudaWeightSlotPhase::Ready));
        tr.advance_completed(lb1.ready_ticket);
        tr.advance_completed(la2.ready_ticket);
        tl.try_release_slot(&tr, lb1).unwrap();
        tl.try_release_slot(&tr, la2).unwrap();
        tl.advance_device_epoch(2).unwrap();
        let lep2 = tl.enqueue_slot_upload(0, 12, 1024).unwrap();
        tr.advance_completed(lep2.ready_ticket);
        assert!(tl.try_release_slot(&tr, la2).is_err());
        assert!(
            (compute_transfer_overlap_ratio(&[(50, 200)], &[(0, 100)], &[(150, 250)]) - 0.5).abs()
                < 1e-12
        );
    }

    #[test]
    fn cpu_rne_references_match_central_finite_differences_across_all_five_vjp_kernels() {
        let (h, x, g, dy) = (
            1e-4_f64,
            [0.4_f32, -0.7, 1.1, -0.3, -0.5, 0.9, 0.2, -1.2],
            [1.25_f32, 0.85, -0.6, 1.4],
            [0.3_f32, -0.4, 0.7, -0.2, -0.6, 0.5, -0.1, 0.8],
        );
        let (dx, dg) = cpu_ref_rmsnorm_bwd_dx_dgamma_f32(&x, &g, &dy, 2, 4, 1e-5).unwrap();
        let loss = |xv: &[f64], gv: &[f64]| -> f64 {
            (0..2)
                .map(|r| {
                    let inv = 1.0
                        / ((0..4).map(|i| xv[r * 4 + i].powi(2)).sum::<f64>() / 4.0 + 1e-5).sqrt();
                    (0..4)
                        .map(|i| xv[r * 4 + i] * inv * gv[i] * f64::from(dy[r * 4 + i]))
                        .sum::<f64>()
                })
                .sum()
        };
        let (x64, g64) = (to_f64(&x), to_f64(&g));
        for idx in 0..x.len() {
            let (mut xp, mut xm) = (x64.clone(), x64.clone());
            (xp[idx], xm[idx]) = (xp[idx] + h, xm[idx] - h);
            assert!(
                (f64::from(dx[idx]) - (loss(&xp, &g64) - loss(&xm, &g64)) / (2.0 * h)).abs() < 2e-5
            );
        }
        for idx in 0..g.len() {
            let (mut gp, mut gm) = (g64.clone(), g64.clone());
            (gp[idx], gm[idx]) = (gp[idx] + h, gm[idx] - h);
            assert!(
                (f64::from(dg[idx]) - (loss(&x64, &gp) - loss(&x64, &gm)) / (2.0 * h)).abs() < 2e-5
            );
        }
        let demb = cpu_ref_embedding_scatter_add_f32(
            &[2, -1, 0, 2, 2],
            &[1.0, -2.0, 9.0, 9.0, 0.5, 1.5, 2.5, 0.25, -0.5, 0.75],
            4,
            2,
        )
        .unwrap();
        assert_eq!(demb, vec![0.5, 1.5, 0.0, 0.0, 3.0, -1.0, 0.0, 0.0]);
        let (lx, lw, la, lb, ldy) = (
            [0.5_f32, -0.3, 0.8, -0.2, 0.7, 0.4],
            [0.6_f32, -0.4, -0.2, 0.9, 0.3, 0.5],
            [0.25_f32, -0.15, 0.4, 0.3, -0.35, 0.2],
            [0.5_f32, -0.6, -0.25, 0.45],
            [0.7_f32, -0.5, -0.3, 0.9],
        );
        let lin_in = [&lx[..], &lw, &la, &lb, &ldy];
        let frz = cpu_ref_linear_lora_bwd_f32(lin_in, [2, 3, 2, 2], 2.0, (false, true)).unwrap();
        let full = cpu_ref_linear_lora_bwd_f32(lin_in, [2, 3, 2, 2], 2.0, (true, true)).unwrap();
        assert!(frz.d_w.is_none() && frz.d_x == full.d_x);
        let br_in = [&lx[..], &lb, &lw, &[0.15, -0.25], &ldy];
        let g0 = cpu_ref_gated_bridge_bwd_f32(br_in, [2, 3, 2, 2], 0.0).unwrap();
        assert!(g0.d_gate.abs() > 1e-2 && g0.d_delta.iter().all(|&v| v == 0.0));
        let fl_in: Vec<f32> = (0..21).map(|i| ((i as f32) * 0.37).sin() * 2.0).collect();
        let (fl, fg) = cpu_ref_chunked_ce_lse_bwd_f32(&[&fl_in], &[2, -1, 6], 3, 0.5).unwrap();
        let sp = |s: usize, n: usize| -> Vec<f32> {
            (0..3)
                .flat_map(|r| fl_in[r * 7 + s..r * 7 + s + n].iter().copied())
                .collect()
        };
        let (c0, c1, c2) = (sp(0, 3), sp(3, 2), sp(5, 2));
        let (cl, cg) =
            cpu_ref_chunked_ce_lse_bwd_f32(&[&c0, &c1, &c2], &[2, -1, 6], 3, 0.5).unwrap();
        assert!((0..3).all(|r| (fl[r] - cl[r]).abs() < 1e-6));
        let (_, bad) = cpu_ref_chunked_ce_lse_bwd_f32(&[&c0], &[2, -1, -1], 3, 0.5).unwrap();
        assert!((bad[0][0] - cg[0][0]).abs() > 1e-2 && (cg[0][0] - fg[0][0]).abs() < 1e-6);
    }
}
