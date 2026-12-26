//! `tv26` `D17` — AMD ROCm / HIP native stream backward training suite, wave32/wave64-agnostic
//! header-free HIPRTC backward kernels, strict `StreamAsync` symbol verification (zero synchronous
//! `hipMemcpy` fallback), and `V12` unregistered-backward negative controls.

#![allow(unsafe_code)]

#[cfg(unix)]
use core::ffi::{c_int, c_uint, c_void};
#[cfg(unix)]
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tensvode_backend_event::{
    CompletionSet, CompletionStatus, EventTracker, SubmissionTicket, TicketIssuer, TimelineId,
};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;

#[cfg(unix)]
use crate::hip_abi::{dlclose, dlopen_c_path, has_raw_sym, load_opt_sym};
use crate::hip_ffi::DynamicHipDriver;
#[cfg(unix)]
use crate::hip_ffi::{
    HIP_EVENT_DISABLE_TIMING, HIP_HOST_MALLOC_DEFAULT, HIP_MEMCPY_DEVICE_TO_HOST,
    HIP_MEMCPY_HOST_TO_DEVICE,
};
#[cfg(unix)]
use crate::hip_memory::{HipDeviceBuffer, HipHostPinnedBuffer};
#[cfg(unix)]
use crate::hip_module::{HipKernelLaunchConfig, HipModule};
#[cfg(unix)]
use crate::hip_queue::{HipEvent, HipStream};
#[cfg(unix)]
use crate::hiprtc::DynamicHipRtc;
use crate::hsaco_offline::extract_global_kernel_entry_names;
#[cfg(unix)]
use crate::kernel_cache::{
    ROCM_KERNEL_ABI_LAYOUT_VERSION, RocmAtomicKernelCache, RocmKernelCacheKeyInput,
};
use crate::rocm_kernels::ROCM_DEVICE_PRELUDE_CPP;

pub const ROCM_STREAM_TRAIN_MODULE_LABEL: &str = "tv_rocm_stream_train_bwd_v1";
pub const ROCM_STREAM_TRAIN_KERNEL_NAMES: &[&str] = &[
    "rocm_tv26_rmsnorm_bwd_dx_dgamma_f32",
    "rocm_tv26_embedding_scatter_add_f32",
    "rocm_tv26_linear_lora_bwd_f32",
    "rocm_tv26_gated_bridge_bwd_f32",
    "rocm_tv26_chunked_ce_lse_bwd_f32",
];

const ROCM_STREAM_TRAIN_BODY_CPP: &str = r#"
extern "C" __global__ void rocm_tv26_rmsnorm_bwd_dx_dgamma_f32(const float* __restrict__ x, const float* __restrict__ gamma, float* __restrict__ inv_rms_buf, const float* __restrict__ dy, float* __restrict__ dx, float* __restrict__ d_gamma, unsigned int m_rows, unsigned int hidden_dim, float eps, unsigned int phase, unsigned int accum_dgamma) {
    __shared__ float sh_buf[256]; unsigned int tid = threadIdx.x, bdim = blockDim.x;
    if (phase == 0u || (phase == 2u && blockIdx.x < m_rows)) {
        unsigned int r = blockIdx.x; if (r >= m_rows) { return; }
        const float* x_row = x + (unsigned long long)r * hidden_dim; const float* dy_row = dy + (unsigned long long)r * hidden_dim; float* dx_row = dx + (unsigned long long)r * hidden_dim; float inv_rms = 0.0f;
        if (phase == 0u) {
            float sq = 0.0f; for (unsigned int i = tid; i < hidden_dim; i += bdim) { float v = x_row[i]; sq += v * v; }
            sh_buf[tid] = sq; __syncthreads(); for (unsigned int s = bdim >> 1u; s > 0u; s >>= 1u) { if (tid < s) { sh_buf[tid] += sh_buf[tid + s]; } __syncthreads(); }
            inv_rms = rsqrtf(sh_buf[0] / (float)hidden_dim + eps); if (tid == 0u) { inv_rms_buf[r] = inv_rms; } __syncthreads();
        } else { inv_rms = inv_rms_buf[r]; }
        float dot = 0.0f; for (unsigned int i = tid; i < hidden_dim; i += bdim) { dot += dy_row[i] * gamma[i] * x_row[i]; }
        sh_buf[tid] = dot; __syncthreads(); for (unsigned int s = bdim >> 1u; s > 0u; s >>= 1u) { if (tid < s) { sh_buf[tid] += sh_buf[tid + s]; } __syncthreads(); }
        float sc = (sh_buf[0] / (float)hidden_dim) * inv_rms * inv_rms; for (unsigned int i = tid; i < hidden_dim; i += bdim) { dx_row[i] = inv_rms * (dy_row[i] * gamma[i] - sc * x_row[i]); }
        return;
    }
    unsigned int col = ((phase == 1u) ? blockIdx.x : (blockIdx.x - m_rows)) * bdim + tid; if (col >= hidden_dim) { return; }
    float acc = 0.0f; for (unsigned int r = 0u; r < m_rows; ++r) { unsigned long long idx = (unsigned long long)r * hidden_dim + col; acc += dy[idx] * x[idx] * inv_rms_buf[r]; }
    d_gamma[col] = ((accum_dgamma != 0u) ? d_gamma[col] : 0.0f) + acc;
}
extern "C" __global__ void rocm_tv26_embedding_scatter_add_f32(const int* __restrict__ token_ids, const float* __restrict__ d_out, float* __restrict__ d_embed, unsigned int num_tokens, unsigned int vocab_size, unsigned int hidden_dim) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y; if (col >= hidden_dim || t >= num_tokens) { return; }
    int tok = token_ids[t]; if (tok < 0 || (unsigned int)tok >= vocab_size) { return; }
    for (unsigned int prev = 0u; prev < t; ++prev) { if (token_ids[prev] == tok) { return; } }
    float acc = d_out[(unsigned long long)t * hidden_dim + col]; for (unsigned int u = t + 1u; u < num_tokens; ++u) { if (token_ids[u] == tok) { acc += d_out[(unsigned long long)u * hidden_dim + col]; } }
    d_embed[(unsigned long long)(unsigned int)tok * hidden_dim + col] += acc;
}
extern "C" __global__ void rocm_tv26_linear_lora_bwd_f32(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ lora_a, const float* __restrict__ lora_b, const float* __restrict__ dy, float* __restrict__ dx, float* __restrict__ dw, float* __restrict__ d_lora_a, float* __restrict__ d_lora_b, float* __restrict__ d_bias, unsigned int m_rows, unsigned int in_dim, unsigned int out_dim, unsigned int rank, float scaling, unsigned int flags) {
    unsigned int c_dw = flags & 1u, c_db = (flags >> 1u) & 1u, accum = (flags >> 2u) & 1u;
    unsigned long long n_dx = (unsigned long long)m_rows * in_dim, n_dw = (c_dw != 0u && dw != 0) ? ((unsigned long long)in_dim * out_dim) : 0ULL, n_da = (rank > 0u && d_lora_a != 0) ? ((unsigned long long)in_dim * rank) : 0ULL, n_db = (rank > 0u && d_lora_b != 0) ? ((unsigned long long)rank * out_dim) : 0ULL, n_dbias = (c_db != 0u && d_bias != 0) ? (unsigned long long)out_dim : 0ULL, gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n_dx) {
        unsigned int r = (unsigned int)(gid / in_dim), i = (unsigned int)(gid % in_dim); const float* dy_row = dy + (unsigned long long)r * out_dim; const float* w_row = w + (unsigned long long)i * out_dim;
        float acc = 0.0f; for (unsigned int o = 0u; o < out_dim; ++o) { acc += dy_row[o] * w_row[o]; }
        if (rank > 0u && lora_a != 0 && lora_b != 0 && scaling != 0.0f) {
            const float* a_row = lora_a + (unsigned long long)i * rank;
            for (unsigned int k = 0u; k < rank; ++k) { const float* b_row = lora_b + (unsigned long long)k * out_dim; float dy_bt = 0.0f; for (unsigned int o = 0u; o < out_dim; ++o) { dy_bt += dy_row[o] * b_row[o]; } acc += scaling * dy_bt * a_row[k]; }
        }
        dx[gid] = acc; return;
    }
    gid -= n_dx;
    if (gid < n_dw) { unsigned int i = (unsigned int)(gid / out_dim), o = (unsigned int)(gid % out_dim); float acc = 0.0f; for (unsigned int r = 0u; r < m_rows; ++r) { acc += x[(unsigned long long)r * in_dim + i] * dy[(unsigned long long)r * out_dim + o]; } dw[gid] = ((accum != 0u) ? dw[gid] : 0.0f) + acc; return; }
    gid -= n_dw;
    if (gid < n_da) { unsigned int i = (unsigned int)(gid / rank), k = (unsigned int)(gid % rank); const float* b_row = lora_b + (unsigned long long)k * out_dim; float acc = 0.0f; for (unsigned int r = 0u; r < m_rows; ++r) { const float* dy_row = dy + (unsigned long long)r * out_dim; float dy_bt = 0.0f; for (unsigned int o = 0u; o < out_dim; ++o) { dy_bt += dy_row[o] * b_row[o]; } acc += scaling * x[(unsigned long long)r * in_dim + i] * dy_bt; } d_lora_a[gid] = ((accum != 0u) ? d_lora_a[gid] : 0.0f) + acc; return; }
    gid -= n_da;
    if (gid < n_db) { unsigned int k = (unsigned int)(gid / out_dim), o = (unsigned int)(gid % out_dim); float acc = 0.0f; for (unsigned int r = 0u; r < m_rows; ++r) { const float* x_row = x + (unsigned long long)r * in_dim; float xa = 0.0f; for (unsigned int i = 0u; i < in_dim; ++i) { xa += x_row[i] * lora_a[(unsigned long long)i * rank + k]; } acc += scaling * xa * dy[(unsigned long long)r * out_dim + o]; } d_lora_b[gid] = ((accum != 0u) ? d_lora_b[gid] : 0.0f) + acc; return; }
    gid -= n_db;
    if (gid < n_dbias) { unsigned int o = (unsigned int)gid; float acc = 0.0f; for (unsigned int r = 0u; r < m_rows; ++r) { acc += dy[(unsigned long long)r * out_dim + o]; } d_bias[o] = ((accum != 0u) ? d_bias[o] : 0.0f) + acc; }
}
extern "C" __global__ void rocm_tv26_gated_bridge_bwd_f32(const float* __restrict__ delta, const float* __restrict__ u_mat, const float* __restrict__ v_mat, const float* __restrict__ c_vec, const float* __restrict__ dy, float* __restrict__ d_base, float* __restrict__ d_delta, float* __restrict__ d_u, float* __restrict__ d_v, float* __restrict__ d_c, float* __restrict__ d_gate, unsigned int m_rows, unsigned int in_dim, unsigned int rank, unsigned int out_dim, float gate, unsigned int accum_params) {
    unsigned long long n_base = (unsigned long long)m_rows * out_dim;
    if (blockIdx.x == 0u) {
        __shared__ float sh_gate[256]; unsigned int tid = threadIdx.x, bdim = blockDim.x; float lg = 0.0f;
        for (unsigned long long idx = tid; idx < n_base; idx += bdim) {
            unsigned int m = (unsigned int)(idx / out_dim), z = (unsigned int)(idx % out_dim); const float* d_row = delta + (unsigned long long)m * in_dim; const float* u_row = u_mat + (unsigned long long)z * rank; float r_mz = c_vec[z];
            for (unsigned int r = 0u; r < rank; ++r) { const float* v_row = v_mat + (unsigned long long)r * in_dim; float hm = 0.0f; for (unsigned int j = 0u; j < in_dim; ++j) { hm += v_row[j] * d_row[j]; } r_mz += u_row[r] * hm; }
            lg += dy[idx] * r_mz;
        }
        sh_gate[tid] = lg; __syncthreads(); for (unsigned int s = bdim >> 1u; s > 0u; s >>= 1u) { if (tid < s) { sh_gate[tid] += sh_gate[tid + s]; } __syncthreads(); }
        if (tid == 0u) { d_gate[0] = ((accum_params != 0u) ? d_gate[0] : 0.0f) + sh_gate[0]; }
        return;
    }
    unsigned long long n_delta = (unsigned long long)m_rows * in_dim, n_u = (unsigned long long)out_dim * rank, n_v = (unsigned long long)rank * in_dim, n_c = (unsigned long long)out_dim, gid = (unsigned long long)(blockIdx.x - 1u) * blockDim.x + threadIdx.x;
    if (gid < n_base) { d_base[gid] = dy[gid]; return; } gid -= n_base;
    if (gid < n_delta) { if (gate == 0.0f) { d_delta[gid] = 0.0f; return; } unsigned int m = (unsigned int)(gid / in_dim), j = (unsigned int)(gid % in_dim); const float* dy_row = dy + (unsigned long long)m * out_dim; float acc = 0.0f; for (unsigned int r = 0u; r < rank; ++r) { float dh = 0.0f; for (unsigned int z = 0u; z < out_dim; ++z) { dh += u_mat[(unsigned long long)z * rank + r] * (gate * dy_row[z]); } acc += v_mat[(unsigned long long)r * in_dim + j] * dh; } d_delta[gid] = acc; return; }
    gid -= n_delta;
    if (gid < n_u) { unsigned int z = (unsigned int)(gid / rank), r = (unsigned int)(gid % rank); float acc = 0.0f; if (gate != 0.0f) { const float* v_row = v_mat + (unsigned long long)r * in_dim; for (unsigned int m = 0u; m < m_rows; ++m) { const float* d_row = delta + (unsigned long long)m * in_dim; float hm = 0.0f; for (unsigned int j = 0u; j < in_dim; ++j) { hm += v_row[j] * d_row[j]; } acc += gate * dy[(unsigned long long)m * out_dim + z] * hm; } } d_u[gid] = ((accum_params != 0u) ? d_u[gid] : 0.0f) + acc; return; }
    gid -= n_u;
    if (gid < n_v) { unsigned int r = (unsigned int)(gid / in_dim), j = (unsigned int)(gid % in_dim); float acc = 0.0f; if (gate != 0.0f) { for (unsigned int m = 0u; m < m_rows; ++m) { const float* dy_row = dy + (unsigned long long)m * out_dim; float dh = 0.0f; for (unsigned int z = 0u; z < out_dim; ++z) { dh += u_mat[(unsigned long long)z * rank + r] * (gate * dy_row[z]); } acc += dh * delta[(unsigned long long)m * in_dim + j]; } } d_v[gid] = ((accum_params != 0u) ? d_v[gid] : 0.0f) + acc; return; }
    gid -= n_v;
    if (gid < n_c) { unsigned int z = (unsigned int)gid; float acc = 0.0f; if (gate != 0.0f) { for (unsigned int m = 0u; m < m_rows; ++m) { acc += gate * dy[(unsigned long long)m * out_dim + z]; } } d_c[z] = ((accum_params != 0u) ? d_c[z] : 0.0f) + acc; }
}
extern "C" __global__ void rocm_tv26_chunked_ce_lse_bwd_f32(const float* __restrict__ logits_chunk, const int* __restrict__ targets, float* __restrict__ running_max, float* __restrict__ running_sum_exp, float* __restrict__ target_logit, float* __restrict__ grad_logits_chunk, float* __restrict__ row_losses, unsigned int m_rows, unsigned int total_vocab, unsigned int vocab_offset, unsigned int chunk_vocab, float inv_global_denom, unsigned int phase) {
    unsigned int r = blockIdx.x; if (r >= m_rows || chunk_vocab == 0u) { return; }
    unsigned int tid = threadIdx.x, bdim = blockDim.x; int tgt = targets[r]; const float* row = logits_chunk + (unsigned long long)r * chunk_vocab;
    if (phase == 0u) {
        if (tgt < 0 || (unsigned int)tgt >= total_vocab) { return; }
        __shared__ float sh_buf[256]; float lmax = -1.0e30f; for (unsigned int v = tid; v < chunk_vocab; v += bdim) { if (row[v] > lmax) { lmax = row[v]; } }
        sh_buf[tid] = lmax; __syncthreads(); for (unsigned int s = bdim >> 1u; s > 0u; s >>= 1u) { if (tid < s && sh_buf[tid + s] > sh_buf[tid]) { sh_buf[tid] = sh_buf[tid + s]; } __syncthreads(); }
        float c_max = sh_buf[0]; __syncthreads(); float lsum = 0.0f; for (unsigned int v = tid; v < chunk_vocab; v += bdim) { lsum += expf(row[v] - c_max); }
        sh_buf[tid] = lsum; __syncthreads(); for (unsigned int s = bdim >> 1u; s > 0u; s >>= 1u) { if (tid < s) { sh_buf[tid] += sh_buf[tid + s]; } __syncthreads(); }
        if (tid == 0u) {
            float om = running_max[r], os = running_sum_exp[r], nm = (om > c_max) ? om : c_max;
            running_max[r] = nm; running_sum_exp[r] = ((os > 0.0f) ? (os * expf(om - nm)) : 0.0f) + sh_buf[0] * expf(c_max - nm);
            unsigned int ut = (unsigned int)tgt; if (ut >= vocab_offset && ut < vocab_offset + chunk_vocab) { target_logit[r] = row[ut - vocab_offset]; }
        }
        return;
    }
    float* grow = grad_logits_chunk + (unsigned long long)r * chunk_vocab;
    if (tgt < 0 || (unsigned int)tgt >= total_vocab) { for (unsigned int v = tid; v < chunk_vocab; v += bdim) { grow[v] = 0.0f; } if (vocab_offset == 0u && tid == 0u && row_losses != 0) { row_losses[r] = 0.0f; } return; }
    float lse = running_max[r] + logf(running_sum_exp[r]);
    if (vocab_offset == 0u && tid == 0u && row_losses != 0) { row_losses[r] = (lse - target_logit[r]) * inv_global_denom; }
    unsigned int ut = (unsigned int)tgt; for (unsigned int v = tid; v < chunk_vocab; v += bdim) { float p = expf(row[v] - lse); grow[v] = (((vocab_offset + v) == ut) ? (p - 1.0f) : p) * inv_global_denom; }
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

#[must_use]
pub fn build_rocm_stream_train_kernels_source() -> String {
    format!("{ROCM_DEVICE_PRELUDE_CPP}\n{ROCM_STREAM_TRAIN_BODY_CPP}")
}

pub fn verify_rocm_stream_train_kernel_source(source: &str) -> CoreResult<()> {
    if source.contains("#include") {
        return Err(bad_layout("ROCm stream HIPRTC source contains #include"));
    }
    let lower = source.to_ascii_lowercase();
    for bad in [
        "0xffffffffffffffff",
        "warpsize == 64",
        "lane < 64",
        "shfl_xor_sync",
        "__ballot64",
    ] {
        if lower.contains(bad) {
            return Err(bad_layout(
                "ROCm stream HIPRTC source contains wave64/CUDA warp token",
            ));
        }
    }
    let parsed = extract_global_kernel_entry_names(source);
    if parsed
        .iter()
        .map(String::as_str)
        .ne(ROCM_STREAM_TRAIN_KERNEL_NAMES.iter().copied())
    {
        return Err(bad_layout(
            "ROCm stream HIPRTC __global__ definitions mismatch",
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RocmStreamBackwardRegistration {
    #[default]
    Unregistered,
    Registered,
}

pub fn ensure_rocm_stream_backward_registered(
    reg: RocmStreamBackwardRegistration,
) -> CoreResult<()> {
    if reg != RocmStreamBackwardRegistration::Registered {
        return Err(unsup("ROCm stream backward not registered"));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RocmStreamExecutionMode {
    #[default]
    StreamAsync,
    HostReferenceVerify,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RocmStreamHardwareStatus {
    HardwareVerified,
    SimulatedMockDriver,
    BlockedNoRocmHardware { reason: String },
    HostReferenceOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RocmAsyncSymbolReport {
    pub has_hip_memcpy_async: bool,
    pub has_hip_stream_wait_event: bool,
    pub has_hip_event_record: bool,
    pub has_hip_host_malloc: bool,
    pub has_hip_host_free: bool,
}

impl RocmAsyncSymbolReport {
    pub fn validate_strict_stream_async(&self) -> CoreResult<()> {
        for (ok, msg) in [
            (
                self.has_hip_memcpy_async,
                "ROCm strict StreamAsync rejected: hipMemcpyAsync missing",
            ),
            (
                self.has_hip_stream_wait_event,
                "ROCm strict StreamAsync rejected: hipStreamWaitEvent missing",
            ),
            (
                self.has_hip_event_record,
                "ROCm strict StreamAsync rejected: hipEventRecord missing",
            ),
            (
                self.has_hip_host_malloc && self.has_hip_host_free,
                "ROCm strict StreamAsync rejected: hipHostMalloc/Free missing",
            ),
        ] {
            if !ok {
                return Err(unsup(msg));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RocmStreamTrainConfig {
    pub device_ordinal: u16,
    pub device_epoch: u32,
    pub registration: RocmStreamBackwardRegistration,
    pub mode: RocmStreamExecutionMode,
    pub workspace_budget_bytes: usize,
    pub pinned_host_budget_bytes: usize,
    pub weight_slot_count: usize,
}

impl Default for RocmStreamTrainConfig {
    fn default() -> Self {
        Self::unregistered_default()
    }
}

impl RocmStreamTrainConfig {
    #[must_use]
    pub const fn unregistered_default() -> Self {
        Self {
            device_ordinal: 0,
            device_epoch: 1,
            registration: RocmStreamBackwardRegistration::Unregistered,
            mode: RocmStreamExecutionMode::StreamAsync,
            workspace_budget_bytes: 256 << 20,
            pinned_host_budget_bytes: 64 << 20,
            weight_slot_count: 2,
        }
    }

    #[must_use]
    pub const fn registered_async(device_ordinal: u16) -> Self {
        Self {
            device_ordinal,
            registration: RocmStreamBackwardRegistration::Registered,
            ..Self::unregistered_default()
        }
    }

    pub fn validate(&self) -> CoreResult<()> {
        ensure_rocm_stream_backward_registered(self.registration)?;
        let nz = self.device_epoch > 0
            && self.workspace_budget_bytes > 0
            && self.pinned_host_budget_bytes > 0;
        if !nz || !(1..=8).contains(&self.weight_slot_count) {
            return Err(CoreError::Config("invalid RocmStreamTrainConfig"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RocmStreamTrainReceipt {
    pub hardware_status: RocmStreamHardwareStatus,
    pub device_name: String,
    pub arch_tag: String,
    pub wavefront_size: u32,
    pub h2d_async_bytes: u64,
    pub d2h_async_bytes: u64,
    pub sync_fallback_bytes: u64,
    pub pinned_allocated_bytes: u64,
    pub device_workspace_peak_bytes: u64,
    pub event_record_count: u64,
    pub stream_wait_event_count: u64,
    pub kernel_launch_count: u64,
    pub code_sha256: String,
}

impl RocmStreamTrainReceipt {
    #[must_use]
    pub fn blocked_no_hardware(reason: impl Into<String>) -> Self {
        Self {
            hardware_status: RocmStreamHardwareStatus::BlockedNoRocmHardware {
                reason: reason.into(),
            },
            device_name: "blocked-no-rocm-hardware".to_string(),
            arch_tag: "unavailable".to_string(),
            wavefront_size: 0,
            h2d_async_bytes: 0,
            d2h_async_bytes: 0,
            sync_fallback_bytes: 0,
            pinned_allocated_bytes: 0,
            device_workspace_peak_bytes: 0,
            event_record_count: 0,
            stream_wait_event_count: 0,
            kernel_launch_count: 0,
            code_sha256: String::new(),
        }
    }

    #[must_use]
    pub fn is_live_hardware_verified(&self) -> bool {
        let hw = self.hardware_status == RocmStreamHardwareStatus::HardwareVerified;
        hw && self.sync_fallback_bytes == 0
            && self.kernel_launch_count > 0
            && self.event_record_count > 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RocmStreamSlotLease {
    pub slot_idx: usize,
    pub device_epoch: u32,
    pub slot_generation: u64,
    pub ready_ticket: SubmissionTicket,
}

#[derive(Debug)]
pub struct RocmStreamTimelineTracker {
    device: DeviceId,
    device_epoch: u32,
    issuers: [TicketIssuer; 3],
    slot_busy: Vec<bool>,
    slot_generations: Vec<u64>,
    slot_completions: Vec<CompletionSet>,
}

impl RocmStreamTimelineTracker {
    pub fn new(device: DeviceId, epoch: u32, slots: usize) -> CoreResult<Self> {
        if epoch == 0 || slots == 0 {
            return Err(CoreError::Config("invalid RocmStreamTimelineTracker"));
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
            slot_busy: vec![false; slots],
            slot_generations: vec![0; slots],
            slot_completions: vec![CompletionSet::new(); slots],
        })
    }

    pub fn begin_upload(&mut self, slot: usize) -> CoreResult<RocmStreamSlotLease> {
        if slot >= self.slot_busy.len() {
            return Err(bad_layout("ROCm slot out of bounds"));
        }
        if self.slot_busy[slot] {
            return Err(exhausted("ROCm slot busy before GPU completion"));
        }
        self.slot_busy[slot] = true;
        self.slot_generations[slot] += 1;
        let tk = self.issuers[0].issue_next();
        let mut cs = CompletionSet::new();
        cs.insert_ticket(tk);
        self.slot_completions[slot] = cs;
        Ok(RocmStreamSlotLease {
            slot_idx: slot,
            device_epoch: self.device_epoch,
            slot_generation: self.slot_generations[slot],
            ready_ticket: tk,
        })
    }

    pub fn attach_compute_and_d2h(
        &mut self,
        tr: &dyn EventTracker,
        lease: RocmStreamSlotLease,
    ) -> CoreResult<SubmissionTicket> {
        self.verify_fresh(lease)?;
        let mk = |q: u16| TimelineId {
            device: self.device,
            generation: self.device_epoch,
            queue: q,
        };
        let mut w1 = CompletionSet::new();
        w1.insert_ticket(lease.ready_ticket);
        tr.enqueue_device_wait(mk(1), &w1)?;
        let cmp_tk = self.issuers[1].issue_next();
        self.slot_completions[lease.slot_idx].insert_ticket(cmp_tk);
        let mut w2 = CompletionSet::new();
        w2.insert_ticket(cmp_tk);
        tr.enqueue_device_wait(mk(2), &w2)?;
        Ok(self.issuers[2].issue_next())
    }

    pub fn release_slot(
        &mut self,
        tr: &dyn EventTracker,
        lease: RocmStreamSlotLease,
    ) -> CoreResult<()> {
        self.verify_fresh(lease)?;
        if tr.poll(&self.slot_completions[lease.slot_idx])? != CompletionStatus::Completed {
            return Err(exhausted("ROCm slot completion fence pending"));
        }
        self.slot_busy[lease.slot_idx] = false;
        self.slot_completions[lease.slot_idx] = CompletionSet::new();
        Ok(())
    }

    fn verify_fresh(&self, l: RocmStreamSlotLease) -> CoreResult<()> {
        let ok = l.device_epoch == self.device_epoch && l.slot_idx < self.slot_busy.len();
        if !ok
            || !self.slot_busy[l.slot_idx]
            || self.slot_generations[l.slot_idx] != l.slot_generation
        {
            return Err(CoreError::DeviceFault {
                device: self.device,
                reason: "stale ROCm slot lease (V06)",
            });
        }
        Ok(())
    }
}

#[cfg(unix)]
type HipMemcpyAsyncRawFn =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> c_int;
#[cfg(unix)]
type HipStreamWaitEventRawFn = unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint) -> c_int;

#[cfg(unix)]
struct RocmAsyncDriverTable {
    lib_handle: *mut c_void,
    report: RocmAsyncSymbolReport,
    hip_memcpy_async: Option<HipMemcpyAsyncRawFn>,
    hip_stream_wait_event: Option<HipStreamWaitEventRawFn>,
}

#[cfg(unix)]
unsafe impl Send for RocmAsyncDriverTable {}
#[cfg(unix)]
unsafe impl Sync for RocmAsyncDriverTable {}

#[cfg(unix)]
impl Drop for RocmAsyncDriverTable {
    fn drop(&mut self) {
        if !self.lib_handle.is_null() {
            // SAFETY: Closes `dlopen` handle opened by `open_from_driver`.
            let _ = unsafe { dlclose(self.lib_handle) };
            self.lib_handle = core::ptr::null_mut();
        }
    }
}

#[cfg(unix)]
impl RocmAsyncDriverTable {
    fn open_from_driver(driver: &DynamicHipDriver) -> CoreResult<Self> {
        // SAFETY: `loaded_path` was validated by `DynamicHipDriver`.
        let h = unsafe { dlopen_c_path(Path::new(driver.loaded_path()))? };
        // SAFETY: Non-null `dlopen` handle with NUL-terminated ASCII symbols.
        let (cp, wt, rep) = unsafe {
            let cp: Option<HipMemcpyAsyncRawFn> = load_opt_sym(h, b"hipMemcpyAsync\0");
            let wt: Option<HipStreamWaitEventRawFn> = load_opt_sym(h, b"hipStreamWaitEvent\0");
            let r = RocmAsyncSymbolReport {
                has_hip_memcpy_async: cp.is_some(),
                has_hip_stream_wait_event: wt.is_some(),
                has_hip_event_record: has_raw_sym(h, b"hipEventRecord\0"),
                has_hip_host_malloc: has_raw_sym(h, b"hipHostMalloc\0"),
                has_hip_host_free: driver.has_host_free() && has_raw_sym(h, b"hipHostFree\0"),
            };
            (cp, wt, r)
        };
        Ok(Self {
            lib_handle: h,
            report: rep,
            hip_memcpy_async: cp,
            hip_stream_wait_event: wt,
        })
    }
}

#[cfg(unix)]
pub fn inspect_rocm_async_entrypoints(
    driver: &DynamicHipDriver,
) -> CoreResult<RocmAsyncSymbolReport> {
    Ok(RocmAsyncDriverTable::open_from_driver(driver)?.report)
}

#[must_use]
pub fn probe_rocm_stream_hardware_status(
    config: &RocmStreamTrainConfig,
) -> RocmStreamHardwareStatus {
    let check = (|| -> CoreResult<bool> {
        config.validate()?;
        #[cfg(unix)]
        {
            let drv = DynamicHipDriver::open_system_or_env()?;
            let rtc = DynamicHipRtc::open_system_or_env()?;
            if config.mode == RocmStreamExecutionMode::StreamAsync {
                inspect_rocm_async_entrypoints(&drv)?.validate_strict_stream_async()?;
            }
            Ok(drv.is_mock_driver() || rtc.is_mock_hiprtc())
        }
        #[cfg(not(unix))]
        {
            Err(unsup("ROCm HIP requires Unix"))
        }
    })();
    match check {
        Ok(true) => RocmStreamHardwareStatus::SimulatedMockDriver,
        Ok(false) => RocmStreamHardwareStatus::HardwareVerified,
        Err(e) => RocmStreamHardwareStatus::BlockedNoRocmHardware {
            reason: e.to_string(),
        },
    }
}

#[cfg(unix)]
fn fence_hip(
    drv: &Arc<DynamicHipDriver>,
    ord: u16,
    wt: HipStreamWaitEventRawFn,
    src: &HipStream,
    dst: &HipStream,
    c: (&mut u64, &mut u64),
) -> CoreResult<()> {
    let mut ev = HipEvent::with_flags(Arc::clone(drv), ord, HIP_EVENT_DISABLE_TIMING)?;
    ev.record(src)?;
    *c.0 += 1;
    // SAFETY: `dst` and `ev` are valid handles on `ord`.
    let rc = unsafe {
        wt(
            dst.raw_handle() as *mut c_void,
            ev.raw_handle() as *mut c_void,
            0,
        )
    };
    let close_res = ev.close();
    drv.check_rc(rc, ord, "hipStreamWaitEvent", "cross-stream fence")?;
    close_res?;
    *c.1 += 1;
    Ok(())
}

#[cfg(unix)]
pub struct RocmStreamTrainSession {
    driver: Arc<DynamicHipDriver>,
    async_table: RocmAsyncDriverTable,
    module: Arc<HipModule>,
    streams: [HipStream; 3],
    config: RocmStreamTrainConfig,
    device_name: String,
    arch_tag: String,
    wavefront_size: u32,
    is_simulated: bool,
    bytes_state: [usize; 3],
    stats: [u64; 5],
}

#[cfg(unix)]
impl RocmStreamTrainSession {
    pub fn open_live_strict(config: RocmStreamTrainConfig) -> CoreResult<Self> {
        config.validate()?;
        let drv = Arc::new(DynamicHipDriver::open_system_or_env()?);
        let rtc = Arc::new(DynamicHipRtc::open_system_or_env()?);
        if drv.is_mock_driver() || rtc.is_mock_hiprtc() {
            return Err(unsup(
                "mock HIP/HIPRTC driver rejected from open_live_strict",
            ));
        }
        Self::from_driver_and_hiprtc(drv, rtc, config, &RocmAtomicKernelCache::new_default_dir())
    }

    pub fn from_driver_and_hiprtc(
        driver: Arc<DynamicHipDriver>,
        hiprtc: Arc<DynamicHipRtc>,
        config: RocmStreamTrainConfig,
        kernel_cache: &RocmAtomicKernelCache,
    ) -> CoreResult<Self> {
        config.validate()?;
        let source = build_rocm_stream_train_kernels_source();
        verify_rocm_stream_train_kernel_source(&source)?;
        let async_table = RocmAsyncDriverTable::open_from_driver(&driver)?;
        if config.mode == RocmStreamExecutionMode::StreamAsync {
            async_table.report.validate_strict_stream_async()?;
        }
        let ord = config.device_ordinal;
        let info = crate::hip_probe::probe_single_hip_device(&driver, ord, true)?;
        let is_sim = info.is_simulated || driver.is_mock_driver() || hiprtc.is_mock_hiprtc();
        let wave = info.wavefront_size.max(32);
        let key = RocmKernelCacheKeyInput {
            program_name: ROCM_STREAM_TRAIN_MODULE_LABEL,
            source: &source,
            extra_flags: &["-O3"],
            arch_tag: &info.arch_tag,
            wavefront_size: wave,
            hiprtc_version: hiprtc.version(),
            driver_version: driver.driver_version().unwrap_or(0),
            runtime_version: driver.runtime_version().unwrap_or(0),
            is_simulated: is_sim,
            abi_layout_version: ROCM_KERNEL_ABI_LAYOUT_VERSION,
        };
        let c = kernel_cache.get_or_compile(&hiprtc, &key)?;
        let hm = HipModule::load(
            Arc::clone(&driver),
            ord,
            ROCM_STREAM_TRAIN_MODULE_LABEL,
            &info.arch_tag,
            &c.code_bytes,
            c.cache_key_sha256,
            c.code_sha256,
            c.cache_hit,
            ROCM_STREAM_TRAIN_KERNEL_NAMES,
        )?;
        let streams = [
            HipStream::new(Arc::clone(&driver), ord)?,
            HipStream::new(Arc::clone(&driver), ord)?,
            HipStream::new(Arc::clone(&driver), ord)?,
        ];
        Ok(Self {
            driver,
            async_table,
            module: Arc::new(hm),
            streams,
            config,
            device_name: info.name,
            arch_tag: info.arch_tag,
            wavefront_size: wave,
            is_simulated: is_sim,
            bytes_state: [0; 3],
            stats: [0; 5],
        })
    }

    #[must_use]
    pub const fn async_symbol_report(&self) -> RocmAsyncSymbolReport {
        self.async_table.report
    }
    #[must_use]
    pub const fn is_simulated(&self) -> bool {
        self.is_simulated
    }

    pub fn alloc_device_workspace(&mut self, byte_len: usize) -> CoreResult<HipDeviceBuffer> {
        let next = self.bytes_state[0].saturating_add(byte_len);
        if next > self.config.workspace_budget_bytes {
            return Err(exhausted("ROCm workspace exceeds budget"));
        }
        let buf = HipDeviceBuffer::alloc(
            Arc::clone(&self.driver),
            self.config.device_ordinal,
            byte_len,
        )?;
        self.bytes_state[0] = next;
        self.bytes_state[1] = self.bytes_state[1].max(next);
        Ok(buf)
    }

    pub fn alloc_pinned_host(&mut self, byte_len: usize) -> CoreResult<HipHostPinnedBuffer> {
        let next = self.bytes_state[2].saturating_add(byte_len);
        if next > self.config.pinned_host_budget_bytes {
            return Err(exhausted("ROCm pinned host exceeds budget"));
        }
        let buf = HipHostPinnedBuffer::alloc(
            Arc::clone(&self.driver),
            self.config.device_ordinal,
            byte_len,
            HIP_HOST_MALLOC_DEFAULT,
        )?;
        self.bytes_state[2] = next;
        Ok(buf)
    }

    pub fn upload_pinned_async_and_fence_compute(
        &mut self,
        dst: &mut HipDeviceBuffer,
        src: &HipHostPinnedBuffer,
        len: usize,
    ) -> CoreResult<()> {
        if len == 0 || len > dst.byte_len() || len > src.byte_len() {
            return Err(bad_layout("ROCm async H2D out of bounds"));
        }
        let cp = self
            .async_table
            .hip_memcpy_async
            .ok_or(unsup("hipMemcpyAsync missing"))?;
        let wt = self
            .async_table
            .hip_stream_wait_event
            .ok_or(unsup("hipStreamWaitEvent missing"))?;
        let ord = self.config.device_ordinal;
        self.driver.set_device(ord)?;
        let st = self.streams[0].raw_handle() as *mut c_void;
        // SAFETY: `dst` and `src` live across `streams[0]`.
        let rc = unsafe {
            cp(
                dst.device_ptr() as *mut c_void,
                src.host_ptr() as *const c_void,
                len,
                HIP_MEMCPY_HOST_TO_DEVICE,
                st,
            )
        };
        self.driver
            .check_rc(rc, ord, "hipMemcpyAsync", "async H2D")?;
        self.stats[0] += len as u64;
        let (mut ev_c, mut wt_c) = (self.stats[2], self.stats[3]);
        fence_hip(
            &self.driver,
            ord,
            wt,
            &self.streams[0],
            &self.streams[1],
            (&mut ev_c, &mut wt_c),
        )?;
        (self.stats[2], self.stats[3]) = (ev_c, wt_c);
        Ok(())
    }

    pub fn fence_compute_and_d2h_pinned_async(
        &mut self,
        dst: &mut HipHostPinnedBuffer,
        src: &HipDeviceBuffer,
        len: usize,
    ) -> CoreResult<()> {
        if len == 0 || len > dst.byte_len() || len > src.byte_len() {
            return Err(bad_layout("ROCm async D2H out of bounds"));
        }
        let cp = self
            .async_table
            .hip_memcpy_async
            .ok_or(unsup("hipMemcpyAsync missing"))?;
        let wt = self
            .async_table
            .hip_stream_wait_event
            .ok_or(unsup("hipStreamWaitEvent missing"))?;
        let ord = self.config.device_ordinal;
        self.driver.set_device(ord)?;
        let (mut ev_c, mut wt_c) = (self.stats[2], self.stats[3]);
        fence_hip(
            &self.driver,
            ord,
            wt,
            &self.streams[1],
            &self.streams[2],
            (&mut ev_c, &mut wt_c),
        )?;
        (self.stats[2], self.stats[3]) = (ev_c, wt_c);
        let st = self.streams[2].raw_handle() as *mut c_void;
        // SAFETY: `dst` and `src` live across `streams[2]`.
        let rc = unsafe {
            cp(
                dst.host_ptr() as *mut c_void,
                src.device_ptr() as *const c_void,
                len,
                HIP_MEMCPY_DEVICE_TO_HOST,
                st,
            )
        };
        self.driver
            .check_rc(rc, ord, "hipMemcpyAsync", "async D2H")?;
        self.stats[1] += len as u64;
        Ok(())
    }

    /// Launches a resolved `rocm_tv26_*` kernel on `compute_stream`.
    ///
    /// # Safety
    /// `params` pointers must match `kernel_name`'s C parameter ABI for the duration of the call.
    pub unsafe fn launch_stream_kernel(
        &mut self,
        name: &str,
        cfg: HipKernelLaunchConfig,
        params: &mut [*mut c_void],
    ) -> CoreResult<()> {
        ensure_rocm_stream_backward_registered(self.config.registration)?;
        // SAFETY: Upheld by caller contract.
        unsafe {
            self.module
                .launch_on_stream(name, cfg, &self.streams[1], params)?;
        }
        self.stats[4] += 1;
        Ok(())
    }

    pub fn synchronize_all_and_receipt(&self) -> CoreResult<RocmStreamTrainReceipt> {
        for s in &self.streams {
            s.synchronize()?;
        }
        let st = if self.is_simulated {
            RocmStreamHardwareStatus::SimulatedMockDriver
        } else {
            RocmStreamHardwareStatus::HardwareVerified
        };
        Ok(RocmStreamTrainReceipt {
            hardware_status: st,
            device_name: self.device_name.clone(),
            arch_tag: self.arch_tag.clone(),
            wavefront_size: self.wavefront_size,
            h2d_async_bytes: self.stats[0],
            d2h_async_bytes: self.stats[1],
            sync_fallback_bytes: 0,
            pinned_allocated_bytes: self.bytes_state[2] as u64,
            device_workspace_peak_bytes: self.bytes_state[1] as u64,
            event_record_count: self.stats[2],
            stream_wait_event_count: self.stats[3],
            kernel_launch_count: self.stats[4],
            code_sha256: self.module.code_sha256().to_string(),
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RocmGatedBridgeBwdOutput {
    pub d_base: Vec<f32>,
    pub d_delta: Vec<f32>,
    pub d_u: Vec<f32>,
    pub d_v: Vec<f32>,
    pub d_c: Vec<f32>,
    pub d_gate: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RocmLinearLoraBwdOutput {
    pub d_x: Vec<f32>,
    pub d_w: Option<Vec<f32>>,
    pub d_lora_a: Vec<f32>,
    pub d_lora_b: Vec<f32>,
    pub d_bias: Option<Vec<f32>>,
}

pub fn rocm_cpu_ref_rmsnorm_bwd_dx_dgamma_f32(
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

pub fn rocm_cpu_ref_embedding_scatter_add_f32(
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
            for col in 0..h {
                acc[ut * h + col] += f64::from(d_out[t * h + col]);
            }
        }
    }
    Ok(to_f32(&acc))
}

pub fn rocm_cpu_ref_linear_lora_bwd_f32(
    ins: [&[f32]; 5],
    dims: [usize; 4],
    scaling: f32,
    flags: (bool, bool),
) -> CoreResult<RocmLinearLoraBwdOutput> {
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
    Ok(RocmLinearLoraBwdOutput {
        d_x: to_f32(&dx64),
        d_w,
        d_lora_a,
        d_lora_b,
        d_bias,
    })
}

pub fn rocm_cpu_ref_gated_bridge_bwd_f32(
    ins: [&[f32]; 5],
    dims: [usize; 4],
    gate: f32,
) -> CoreResult<RocmGatedBridgeBwdOutput> {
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
    Ok(RocmGatedBridgeBwdOutput {
        d_base: dy.to_vec(),
        d_delta,
        d_u,
        d_v,
        d_c,
        d_gate,
    })
}

pub fn rocm_cpu_ref_chunked_ce_lse_bwd_f32(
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
    use std::process::Command;
    use tensvode_backend_core::{ComputeBackend, LogicalOpKind};
    use tensvode_backend_event::ControllableEventTracker;
    use tensvode_core_dtype::DType;

    use crate::{RocmArchProfile, RocmBackendHandle};

    #[test]
    fn rocm_stream_train_source_is_header_free_wave32_wave64_clean_and_preserves_v12_default() {
        let src = build_rocm_stream_train_kernels_source();
        verify_rocm_stream_train_kernel_source(&src).unwrap();
        assert!(
            verify_rocm_stream_train_kernel_source(&format!("#include <hip/hip.h>\n{src}"))
                .is_err()
        );
        assert!(
            verify_rocm_stream_train_kernel_source(&format!("{src}\n// 0xffffffffffffffffULL"))
                .is_err()
        );
        assert!(
            RocmStreamTrainConfig::default()
                .validate()
                .unwrap_err()
                .to_string()
                .contains("not registered")
        );
        let sim = RocmBackendHandle::new_simulated_for_ci(
            DeviceId(0),
            RocmArchProfile::Cdna3Gfx942,
            None,
        );
        assert!(!sim.supports_op(LogicalOpKind::MatMul, DType::FP32, true));
        assert!(!sim.supports_op(LogicalOpKind::RmsNorm, DType::FP32, true));
    }

    #[cfg(unix)]
    fn compile_stub(tag: &str, c_code: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("tv26_rocm_stub_{}_{}", std::process::id(), tag));
        let _ = std::fs::create_dir_all(&dir);
        let (c_p, lib_p) = (
            dir.join("s.c"),
            dir.join(if cfg!(target_os = "macos") {
                "libs.dylib"
            } else {
                "libs.so"
            }),
        );
        std::fs::write(&c_p, c_code).unwrap();
        let flags = [
            "-shared", "-fPIC", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
        ];
        assert!(
            Command::new("cc")
                .args(flags)
                .arg(&c_p)
                .arg("-o")
                .arg(&lib_p)
                .status()
                .unwrap()
                .success()
        );
        lib_p
    }

    #[cfg(unix)]
    #[test]
    fn strict_stream_async_rejects_missing_hip_memcpy_async_or_stream_wait_without_sync_fallback() {
        let base_stub = r#"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
uint32_t tv_mock_hip_driver_marker(void) { return 0x54564D4Bu; }
int hipGetDeviceCount(int *c) { *c = 1; return 0; } int hipSetDevice(int d) { (void)d; return 0; }
int hipDeviceGetName(char *n, int l, int d) { (void)d; if (l > 16) memcpy(n, "AMD Instinct MI300X", 20); return 0; }
int hipMemGetInfo(size_t *f, size_t *t) { *f = 16ULL<<30; *t = 32ULL<<30; return 0; }
int hipMalloc(void **p, size_t s) { *p = calloc(1, s ? s : 16); return 0; } int hipFree(void *p) { free(p); return 0; }
int hipHostMalloc(void **p, size_t s, unsigned int fl) { (void)fl; *p = calloc(1, s ? s : 16); return 0; } int hipHostFree(void *p) { free(p); return 0; }
int hipMemcpy(void *d, const void *s, size_t n, int k) { (void)k; if (n) memmove(d, s, n); return 0; } int hipMemset(void *d, int v, size_t n) { if (n) memset(d, v, n); return 0; }
int hipStreamCreate(void **st) { *st = calloc(1, 16); return 0; } int hipStreamSynchronize(void *st) { (void)st; return 0; } int hipStreamDestroy(void *st) { free(st); return 0; }
int hipEventCreateWithFlags(void **ev, unsigned int fl) { (void)fl; *ev = calloc(1, 16); return 0; } int hipEventRecord(void *ev, void *st) { (void)ev; (void)st; return 0; }
int hipEventSynchronize(void *ev) { (void)ev; return 0; } int hipEventElapsedTime(float *ms, void *a, void *b) { (void)a; (void)b; *ms = 0.01f; return 0; } int hipEventDestroy(void *ev) { free(ev); return 0; }
"#;
        let drv1 = DynamicHipDriver::open_path(&compile_stub("no_async", base_stub)).unwrap();
        let rep1 = inspect_rocm_async_entrypoints(&drv1).unwrap();
        assert!(
            !rep1.has_hip_memcpy_async
                && rep1
                    .validate_strict_stream_async()
                    .unwrap_err()
                    .to_string()
                    .contains("hipMemcpyAsync")
        );

        let stub2 = format!(
            "{base_stub}\nint hipMemcpyAsync(void *d, const void *s, size_t n, int k, void *st) {{ (void)k; (void)st; if (n) memmove(d, s, n); return 0; }}\n"
        );
        let drv2 = DynamicHipDriver::open_path(&compile_stub("no_wait", &stub2)).unwrap();
        let rep2 = inspect_rocm_async_entrypoints(&drv2).unwrap();
        assert!(rep2.has_hip_memcpy_async && !rep2.has_hip_stream_wait_event);
        assert!(
            rep2.validate_strict_stream_async()
                .unwrap_err()
                .to_string()
                .contains("hipStreamWaitEvent")
        );

        let mock_c = std::fs::read_to_string(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("c_tests/mock_hip_driver.c"),
        )
        .unwrap();
        let full_c = format!(
            "{mock_c}\nint hipStreamWaitEvent(void *s, void *e, unsigned int f) {{ (void)s; (void)e; (void)f; return 0; }}\n"
        );
        let lib_full = compile_stub("full_async", &full_c);
        let drv_full = Arc::new(DynamicHipDriver::open_path(&lib_full).unwrap());
        let rtc_full = Arc::new(DynamicHipRtc::open_path(&lib_full).unwrap());
        let src = build_rocm_stream_train_kernels_source();
        for arch in ["gfx942", "gfx1201", "gfx1151"] {
            assert!(
                !rtc_full
                    .compile_hip_source(&src, "rocm_tv26.hip", arch, &["-O3"])
                    .unwrap()
                    .code_bytes
                    .is_empty()
            );
        }
        let cache_dir =
            std::env::temp_dir().join(format!("tv26_rocm_stream_kc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_dir);
        let kc = RocmAtomicKernelCache::with_dir(&cache_dir);
        let unreg = RocmStreamTrainConfig::unregistered_default();
        assert!(
            RocmStreamTrainSession::from_driver_and_hiprtc(
                Arc::clone(&drv_full),
                Arc::clone(&rtc_full),
                unreg,
                &kc
            )
            .is_err()
        );

        let mut sess = RocmStreamTrainSession::from_driver_and_hiprtc(
            drv_full,
            rtc_full,
            RocmStreamTrainConfig::registered_async(4),
            &kc,
        )
        .unwrap();
        let mut h_in = sess.alloc_pinned_host(64).unwrap();
        let mut d_buf = sess.alloc_device_workspace(64).unwrap();
        let mut h_out = sess.alloc_pinned_host(64).unwrap();
        h_in.write_bytes(0, &[0x42_u8; 64]).unwrap();
        sess.upload_pinned_async_and_fence_compute(&mut d_buf, &h_in, 64)
            .unwrap();
        sess.fence_compute_and_d2h_pinned_async(&mut h_out, &d_buf, 64)
            .unwrap();
        let r = sess.synchronize_all_and_receipt().unwrap();
        assert_eq!(h_out.as_bytes(), &[0x42_u8; 64]);
        assert!(
            r.h2d_async_bytes == 64
                && r.d2h_async_bytes == 64
                && r.sync_fallback_bytes == 0
                && !r.is_live_hardware_verified()
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn rocm_cpu_rne_parity_v06_stale_lease_and_driverless_honesty() {
        let cfg = RocmStreamTrainConfig::registered_async(0);
        if DynamicHipDriver::open_system_or_env().is_err() {
            assert!(matches!(
                probe_rocm_stream_hardware_status(&cfg),
                RocmStreamHardwareStatus::BlockedNoRocmHardware { .. }
            ));
            assert!(
                !RocmStreamTrainReceipt::blocked_no_hardware("no AMD GPU")
                    .is_live_hardware_verified()
            );
        }
        let tr = ControllableEventTracker::new();
        let mut tl = RocmStreamTimelineTracker::new(DeviceId(0), 1, 2).unwrap();
        let l1 = tl.begin_upload(0).unwrap();
        let _ = tl.attach_compute_and_d2h(&tr, l1).unwrap();
        tr.advance_completed(l1.ready_ticket);
        assert!(tl.release_slot(&tr, l1).is_err());

        let (dx, dg) = rocm_cpu_ref_rmsnorm_bwd_dx_dgamma_f32(
            &[0.5, -1.0, 1.5, -0.25],
            &[1.1, 0.9],
            &[0.4, -0.6, -0.2, 0.8],
            2,
            2,
            1e-5,
        )
        .unwrap();
        assert!(dx.len() == 4 && dg.iter().any(|&v| v.abs() > 1e-3));
        assert_eq!(
            rocm_cpu_ref_embedding_scatter_add_f32(
                &[1, 0, 1, -1],
                &[1.0, 2.0, 3.0, 4.0, 0.5, -0.5, 9.0, 9.0],
                3,
                2
            )
            .unwrap(),
            vec![3.0, 4.0, 1.5, 1.5, 0.0, 0.0]
        );
        let lin_in = [
            &[1.0_f32, -0.5][..],
            &[0.4, 0.8],
            &[0.2, -0.3],
            &[0.5],
            &[1.2],
        ];
        let lora =
            rocm_cpu_ref_linear_lora_bwd_f32(lin_in, [1, 2, 1, 1], 2.0, (false, true)).unwrap();
        assert!(lora.d_w.is_none() && lora.d_bias == Some(vec![1.2]));
        let br_in = [
            &[0.5_f32, -0.4][..],
            &[0.7, -0.2],
            &[0.3, 0.6],
            &[0.1, -0.1],
            &[0.9, -0.5],
        ];
        let br0 = rocm_cpu_ref_gated_bridge_bwd_f32(br_in, [1, 2, 1, 2], 0.0).unwrap();
        assert!(br0.d_gate.abs() > 1e-3 && br0.d_delta == vec![0.0, 0.0]);
        let (losses, grads) =
            rocm_cpu_ref_chunked_ce_lse_bwd_f32(&[&[1.0, 2.0], &[0.5, -0.5]], &[3], 1, 1.0)
                .unwrap();
        assert!(
            losses[0] > 0.0 && grads[0].iter().chain(grads[1].iter()).sum::<f32>().abs() < 1e-6
        );
    }
}
