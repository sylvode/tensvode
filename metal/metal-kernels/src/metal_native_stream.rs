//! `tv26` `D18` — Live Apple Silicon Metal device-scratch dual-tap readout, joint VJP compute
//! shaders, command-buffer completion-fenced `StorageModeShared` page pool (`N5`, `V06`),
//! `StorageModePrivate` + explicit `MTLBlitCommandEncoder` staging, and UMA unique byte ledger.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tensvode_backend_event::{
    CompletionSet, CompletionStatus, ControllableEventTracker, EventTracker, SubmissionTicket,
    TicketIssuer, TimelineId,
};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use {
    crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        pipeline_from_library, read_shared_output_buffer,
    },
    core::ffi::c_void,
    objc2::msg_send,
    objc2::rc::Retained,
    objc2::runtime::{AnyObject, ProtocolObject},
    objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions, MTLSharedEvent,
    },
    std::time::Instant,
};

pub const MSL_NATIVE_STREAM_TRAIN_KERNELS: [&str; 6] = [
    "metal_tv26_dual_tap_readout_f32",
    "metal_tv26_rmsnorm_bwd_dx_dgamma_f32",
    "metal_tv26_linear_lora_bwd_f32",
    "metal_tv26_gated_bridge_bwd_f32",
    "metal_tv26_embedding_scatter_add_f32",
    "metal_tv26_chunked_ce_lse_bwd_f32",
];

pub const MSL_NATIVE_STREAM_TRAIN_SOURCE: &str = r#"#include <metal_stdlib>
using namespace metal;
struct DualTapParams { uint batch_size, seq_len, hidden_dim, k_max, state_dim, _p0, _p1, _p2; }; struct RmsBwdParams { uint m_rows, hidden_dim; float eps; uint phase, accum_dgamma, _p0, _p1, _p2; }; struct LinearLoraBwdParams { uint m_rows, in_dim, out_dim, rank; float scaling; uint flags, _p0, _p1; }; struct GatedBridgeBwdParams { uint m_rows, in_dim, rank, out_dim; float gate; uint accum_params, _p0, _p1; }; struct EmbedScatterParams { uint num_tokens, vocab_size, hidden_dim, _p0; }; struct ChunkedCeLseParams { uint m_rows, total_vocab, vocab_offset, chunk_vocab; float inv_global_denom; uint phase, _p0, _p1; };
kernel void metal_tv26_dual_tap_readout_f32(device const float* HScratch [[buffer(0)]], device const uint* StatePos [[buffer(1)]], device const uint* ChoicePos [[buffer(2)]], device const float* WChoice [[buffer(3)]], device const uint* LegalMask [[buffer(4)]], device const float* Ps [[buffer(5)]], device const float* Bs [[buffer(6)]], device float* HStateOut [[buffer(7)]], device float* HChoiceOut [[buffer(8)]], device float* ChoiceScoresOut [[buffer(9)]], device float* ZStateOut [[buffer(10)]], constant DualTapParams& p [[buffer(11)]], uint gid [[thread_position_in_grid]]) {
    uint sb = 2u * p.hidden_dim + p.k_max + p.state_dim; if (gid >= p.batch_size * sb) return; uint b = gid / sb, rem = gid % sb, sp = StatePos[b], cp = ChoicePos[b]; if (sp >= p.seq_len || cp >= p.seq_len) return;
    device const float* hs = HScratch + (ulong(b) * p.seq_len + sp) * p.hidden_dim; device const float* hc = HScratch + (ulong(b) * p.seq_len + cp) * p.hidden_dim;
    if (rem < p.hidden_dim) { HStateOut[ulong(b) * p.hidden_dim + rem] = hs[rem]; return; } rem -= p.hidden_dim; if (rem < p.hidden_dim) { HChoiceOut[ulong(b) * p.hidden_dim + rem] = hc[rem]; return; } rem -= p.hidden_dim;
    if (rem < p.k_max) { ulong oi = ulong(b) * p.k_max + rem; if (LegalMask[oi] == 0u) { ChoiceScoresOut[oi] = -1.0e30f; return; } device const float* wk = WChoice + ulong(rem) * p.hidden_dim; float acc = 0.0f; for (uint i = 0u; i < p.hidden_dim; ++i) acc = fma(wk[i], hc[i], acc); ChoiceScoresOut[oi] = acc; return; }
    uint z = rem - p.k_max; device const float* pz = Ps + ulong(z) * p.hidden_dim; float acc = Bs[z]; for (uint i = 0u; i < p.hidden_dim; ++i) acc = fma(pz[i], hs[i], acc); ZStateOut[ulong(b) * p.state_dim + z] = acc;
}
kernel void metal_tv26_rmsnorm_bwd_dx_dgamma_f32(device const float* X [[buffer(0)]], device const float* Gamma [[buffer(1)]], device float* InvRms [[buffer(2)]], device const float* DY [[buffer(3)]], device float* DX [[buffer(4)]], device float* DGamma [[buffer(5)]], constant RmsBwdParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
    threadgroup float sh_buf[256];
    if (p.phase == 0u || (p.phase == 2u && tgid < p.m_rows)) {
        uint r = tgid; if (r >= p.m_rows) return; device const float* x_row = X + ulong(r) * p.hidden_dim; device const float* dy_row = DY + ulong(r) * p.hidden_dim; device float* dx_row = DX + ulong(r) * p.hidden_dim; float inv_rms = 0.0f;
        if (p.phase == 0u) { float sq = 0.0f; for (uint i = lid; i < p.hidden_dim; i += tg_size) { float v = x_row[i]; sq = fma(v, v, sq); } sh_buf[lid] = sq; threadgroup_barrier(mem_flags::mem_threadgroup); for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) { if (lid < s) sh_buf[lid] += sh_buf[lid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); } inv_rms = rsqrt(sh_buf[0] / float(p.hidden_dim) + p.eps); if (lid == 0u) InvRms[r] = inv_rms; threadgroup_barrier(mem_flags::mem_threadgroup); } else { inv_rms = InvRms[r]; }
        float dot = 0.0f; for (uint i = lid; i < p.hidden_dim; i += tg_size) dot = fma(dy_row[i] * Gamma[i], x_row[i], dot); sh_buf[lid] = dot; threadgroup_barrier(mem_flags::mem_threadgroup); for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) { if (lid < s) sh_buf[lid] += sh_buf[lid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
        float sc = (sh_buf[0] / float(p.hidden_dim)) * inv_rms * inv_rms; for (uint i = lid; i < p.hidden_dim; i += tg_size) dx_row[i] = inv_rms * (dy_row[i] * Gamma[i] - sc * x_row[i]); return;
    }
    uint col = ((p.phase == 1u) ? tgid : (tgid - p.m_rows)) * tg_size + lid; if (col >= p.hidden_dim) return; float acc = 0.0f; for (uint r = 0u; r < p.m_rows; ++r) { ulong idx = ulong(r) * p.hidden_dim + col; acc = fma(DY[idx] * X[idx], InvRms[r], acc); } DGamma[col] = ((p.accum_dgamma != 0u) ? DGamma[col] : 0.0f) + acc;
}
kernel void metal_tv26_linear_lora_bwd_f32(device const float* X [[buffer(0)]], device const float* W [[buffer(1)]], device const float* LoraA [[buffer(2)]], device const float* LoraB [[buffer(3)]], device const float* DY [[buffer(4)]], device float* DX [[buffer(5)]], device float* DW [[buffer(6)]], device float* DLoraA [[buffer(7)]], device float* DLoraB [[buffer(8)]], device float* DBias [[buffer(9)]], constant LinearLoraBwdParams& p [[buffer(10)]], uint gid_u32 [[thread_position_in_grid]]) {
    uint c_dw = p.flags & 1u, c_db = (p.flags >> 1u) & 1u, accum = (p.flags >> 2u) & 1u; ulong n_dx = ulong(p.m_rows) * p.in_dim, n_dw = (c_dw != 0u) ? (ulong(p.in_dim) * p.out_dim) : 0ul, n_da = (p.rank > 0u) ? (ulong(p.in_dim) * p.rank) : 0ul, n_db = (p.rank > 0u) ? (ulong(p.rank) * p.out_dim) : 0ul, n_dbias = (c_db != 0u) ? ulong(p.out_dim) : 0ul, gid = ulong(gid_u32);
    if (gid < n_dx) { uint r = uint(gid / p.in_dim), i = uint(gid % p.in_dim); device const float* dy_row = DY + ulong(r) * p.out_dim; device const float* w_row = W + ulong(i) * p.out_dim; float acc = 0.0f; for (uint o = 0u; o < p.out_dim; ++o) acc = fma(dy_row[o], w_row[o], acc); if (p.rank > 0u && p.scaling != 0.0f) { device const float* a_row = LoraA + ulong(i) * p.rank; for (uint k = 0u; k < p.rank; ++k) { device const float* b_row = LoraB + ulong(k) * p.out_dim; float dy_bt = 0.0f; for (uint o = 0u; o < p.out_dim; ++o) dy_bt = fma(dy_row[o], b_row[o], dy_bt); acc = fma(p.scaling * dy_bt, a_row[k], acc); } } DX[gid] = acc; return; } gid -= n_dx;
    if (gid < n_dw) { uint i = uint(gid / p.out_dim), o = uint(gid % p.out_dim); float acc = 0.0f; for (uint r = 0u; r < p.m_rows; ++r) acc = fma(X[ulong(r) * p.in_dim + i], DY[ulong(r) * p.out_dim + o], acc); DW[gid] = ((accum != 0u) ? DW[gid] : 0.0f) + acc; return; } gid -= n_dw;
    if (gid < n_da) { uint i = uint(gid / p.rank), k = uint(gid % p.rank); device const float* b_row = LoraB + ulong(k) * p.out_dim; float acc = 0.0f; for (uint r = 0u; r < p.m_rows; ++r) { device const float* dy_row = DY + ulong(r) * p.out_dim; float dy_bt = 0.0f; for (uint o = 0u; o < p.out_dim; ++o) dy_bt = fma(dy_row[o], b_row[o], dy_bt); acc = fma(p.scaling * X[ulong(r) * p.in_dim + i], dy_bt, acc); } DLoraA[gid] = ((accum != 0u) ? DLoraA[gid] : 0.0f) + acc; return; } gid -= n_da;
    if (gid < n_db) { uint k = uint(gid / p.out_dim), o = uint(gid % p.out_dim); float acc = 0.0f; for (uint r = 0u; r < p.m_rows; ++r) { device const float* x_row = X + ulong(r) * p.in_dim; float xa = 0.0f; for (uint i = 0u; i < p.in_dim; ++i) xa = fma(x_row[i], LoraA[ulong(i) * p.rank + k], xa); acc = fma(p.scaling * xa, DY[ulong(r) * p.out_dim + o], acc); } DLoraB[gid] = ((accum != 0u) ? DLoraB[gid] : 0.0f) + acc; return; } gid -= n_db;
    if (gid < n_dbias) { uint o = uint(gid); float acc = 0.0f; for (uint r = 0u; r < p.m_rows; ++r) acc += DY[ulong(r) * p.out_dim + o]; DBias[o] = ((accum != 0u) ? DBias[o] : 0.0f) + acc; }
}
kernel void metal_tv26_gated_bridge_bwd_f32(device const float* Delta [[buffer(0)]], device const float* U [[buffer(1)]], device const float* V [[buffer(2)]], device const float* C [[buffer(3)]], device const float* DY [[buffer(4)]], device float* DBase [[buffer(5)]], device float* DDelta [[buffer(6)]], device float* DU [[buffer(7)]], device float* DV [[buffer(8)]], device float* DC [[buffer(9)]], device float* DGate [[buffer(10)]], constant GatedBridgeBwdParams& p [[buffer(11)]], uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
    ulong n_base = ulong(p.m_rows) * p.out_dim;
    if (tgid == 0u) { threadgroup float sh_gate[256]; float lg = 0.0f; for (ulong idx = lid; idx < n_base; idx += tg_size) { uint m = uint(idx / p.out_dim), z = uint(idx % p.out_dim); device const float* d_row = Delta + ulong(m) * p.in_dim; device const float* u_row = U + ulong(z) * p.rank; float r_mz = C[z]; for (uint r = 0u; r < p.rank; ++r) { device const float* v_row = V + ulong(r) * p.in_dim; float hm = 0.0f; for (uint j = 0u; j < p.in_dim; ++j) hm = fma(v_row[j], d_row[j], hm); r_mz = fma(u_row[r], hm, r_mz); } lg = fma(DY[idx], r_mz, lg); } sh_gate[lid] = lg; threadgroup_barrier(mem_flags::mem_threadgroup); for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) { if (lid < s) sh_gate[lid] += sh_gate[lid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); } if (lid == 0u) DGate[0] = ((p.accum_params != 0u) ? DGate[0] : 0.0f) + sh_gate[0]; return; }
    ulong n_delta = ulong(p.m_rows) * p.in_dim, n_u = ulong(p.out_dim) * p.rank, n_v = ulong(p.rank) * p.in_dim, n_c = ulong(p.out_dim), gid = ulong(tgid - 1u) * tg_size + lid;
    if (gid < n_base) { DBase[gid] = DY[gid]; return; } gid -= n_base;
    if (gid < n_delta) { if (p.gate == 0.0f) { DDelta[gid] = 0.0f; return; } uint m = uint(gid / p.in_dim), j = uint(gid % p.in_dim); device const float* dy_row = DY + ulong(m) * p.out_dim; float acc = 0.0f; for (uint r = 0u; r < p.rank; ++r) { float dh = 0.0f; for (uint z = 0u; z < p.out_dim; ++z) dh = fma(U[ulong(z) * p.rank + r], p.gate * dy_row[z], dh); acc = fma(V[ulong(r) * p.in_dim + j], dh, acc); } DDelta[gid] = acc; return; } gid -= n_delta;
    if (gid < n_u) { uint z = uint(gid / p.rank), r = uint(gid % p.rank); float acc = 0.0f; if (p.gate != 0.0f) { device const float* v_row = V + ulong(r) * p.in_dim; for (uint m = 0u; m < p.m_rows; ++m) { device const float* d_row = Delta + ulong(m) * p.in_dim; float hm = 0.0f; for (uint j = 0u; j < p.in_dim; ++j) hm = fma(v_row[j], d_row[j], hm); acc = fma(p.gate * DY[ulong(m) * p.out_dim + z], hm, acc); } } DU[gid] = ((p.accum_params != 0u) ? DU[gid] : 0.0f) + acc; return; } gid -= n_u;
    if (gid < n_v) { uint r = uint(gid / p.in_dim), j = uint(gid % p.in_dim); float acc = 0.0f; if (p.gate != 0.0f) { for (uint m = 0u; m < p.m_rows; ++m) { device const float* dy_row = DY + ulong(m) * p.out_dim; float dh = 0.0f; for (uint z = 0u; z < p.out_dim; ++z) dh = fma(U[ulong(z) * p.rank + r], p.gate * dy_row[z], dh); acc = fma(dh, Delta[ulong(m) * p.in_dim + j], acc); } } DV[gid] = ((p.accum_params != 0u) ? DV[gid] : 0.0f) + acc; return; } gid -= n_v;
    if (gid < n_c) { uint z = uint(gid); float acc = 0.0f; if (p.gate != 0.0f) { for (uint m = 0u; m < p.m_rows; ++m) acc = fma(p.gate, DY[ulong(m) * p.out_dim + z], acc); } DC[z] = ((p.accum_params != 0u) ? DC[z] : 0.0f) + acc; }
}
kernel void metal_tv26_embedding_scatter_add_f32(device const int* TokenIds [[buffer(0)]], device const float* DOut [[buffer(1)]], device float* DEmbed [[buffer(2)]], constant EmbedScatterParams& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    uint col = gid.x, t = gid.y; if (col >= p.hidden_dim || t >= p.num_tokens) return; int tok = TokenIds[t]; if (tok < 0 || uint(tok) >= p.vocab_size) return;
    for (uint prev = 0u; prev < t; ++prev) { if (TokenIds[prev] == tok) return; } float acc = DOut[ulong(t) * p.hidden_dim + col]; for (uint u = t + 1u; u < p.num_tokens; ++u) { if (TokenIds[u] == tok) acc += DOut[ulong(u) * p.hidden_dim + col]; } DEmbed[ulong(uint(tok)) * p.hidden_dim + col] += acc;
}
kernel void metal_tv26_chunked_ce_lse_bwd_f32(device const float* LogitsChunk [[buffer(0)]], device const int* Targets [[buffer(1)]], device float* RunningMax [[buffer(2)]], device float* RunningSumExp [[buffer(3)]], device float* TargetLogit [[buffer(4)]], device float* GradLogitsChunk [[buffer(5)]], device float* RowLosses [[buffer(6)]], constant ChunkedCeLseParams& p [[buffer(7)]], uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
    uint r = tgid; if (r >= p.m_rows || p.chunk_vocab == 0u) return; int tgt = Targets[r]; device const float* row = LogitsChunk + ulong(r) * p.chunk_vocab;
    if (p.phase == 0u) {
        if (tgt < 0 || uint(tgt) >= p.total_vocab) return; threadgroup float sh_buf[256]; float lmax = -1.0e30f; for (uint v = lid; v < p.chunk_vocab; v += tg_size) lmax = max(lmax, row[v]);
        sh_buf[lid] = lmax; threadgroup_barrier(mem_flags::mem_threadgroup); for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) { if (lid < s) sh_buf[lid] = max(sh_buf[lid], sh_buf[lid + s]); threadgroup_barrier(mem_flags::mem_threadgroup); }
        float c_max = sh_buf[0]; threadgroup_barrier(mem_flags::mem_threadgroup); float lsum = 0.0f; for (uint v = lid; v < p.chunk_vocab; v += tg_size) lsum += exp(row[v] - c_max);
        sh_buf[lid] = lsum; threadgroup_barrier(mem_flags::mem_threadgroup); for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) { if (lid < s) sh_buf[lid] += sh_buf[lid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
        if (lid == 0u) { float om = RunningMax[r], os = RunningSumExp[r], nm = max(om, c_max); RunningMax[r] = nm; RunningSumExp[r] = ((os > 0.0f) ? (os * exp(om - nm)) : 0.0f) + sh_buf[0] * exp(c_max - nm); uint ut = uint(tgt); if (ut >= p.vocab_offset && ut < p.vocab_offset + p.chunk_vocab) TargetLogit[r] = row[ut - p.vocab_offset]; } return;
    }
    device float* grow = GradLogitsChunk + ulong(r) * p.chunk_vocab; if (tgt < 0 || uint(tgt) >= p.total_vocab) { for (uint v = lid; v < p.chunk_vocab; v += tg_size) grow[v] = 0.0f; if (p.vocab_offset == 0u && lid == 0u) RowLosses[r] = 0.0f; return; }
    float lse = RunningMax[r] + log(max(RunningSumExp[r], 1.0e-30f)); if (p.vocab_offset == 0u && lid == 0u) RowLosses[r] = (lse - TargetLogit[r]) * p.inv_global_denom;
    uint ut = uint(tgt); for (uint v = lid; v < p.chunk_vocab; v += tg_size) { float pr = exp(row[v] - lse); grow[v] = (((p.vocab_offset + v) == ut) ? (pr - 1.0f) : pr) * p.inv_global_denom; }
}"#;

const fn bad_layout(msg: &'static str) -> CoreError {
    CoreError::InvalidLayout(msg)
}
const fn exhausted(msg: &'static str) -> CoreError {
    CoreError::ResourceExhausted(msg)
}
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
const fn fault0(reason: &'static str) -> CoreError {
    CoreError::DeviceFault {
        device: DeviceId(0),
        reason,
    }
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&u, &v)| f64::from(u) * f64::from(v))
        .sum()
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MetalStreamPageError {
    PageBusyBeforeGpuCompletion,
    StaleLeaseCallback,
    CommandBufferCapExceeded,
    UmaBudgetExceeded,
    UnknownPageId,
}

impl core::fmt::Display for MetalStreamPageError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

/// Apple Silicon UMA unique physical byte ledger (`§7.4`, `§8.1`, `N5`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetalUmaMemoryLedger {
    pub budget_ceiling_bytes: u64,
    shared_buffers: BTreeMap<u64, u64>,
    private_buffers: BTreeMap<u64, u64>,
    pub unique_shared_uma_bytes: u64,
    pub private_gpu_bytes: u64,
    pub explicit_blit_copy_bytes: u64,
    pub cpu_staging_copy_bytes: u64,
    pub peak_unique_physical_bytes: u64,
}

impl MetalUmaMemoryLedger {
    pub fn new(budget: u64) -> CoreResult<Self> {
        if budget == 0 {
            return Err(CoreError::Config("MetalUmaMemoryLedger zero budget"));
        }
        Ok(Self {
            budget_ceiling_bytes: budget,
            ..Self::default()
        })
    }

    #[must_use]
    pub const fn current_unique_physical_bytes(&self) -> u64 {
        self.unique_shared_uma_bytes + self.private_gpu_bytes
    }
    #[must_use]
    pub const fn is_zero_copy(&self) -> bool {
        let no_cp = self.explicit_blit_copy_bytes == 0 && self.cpu_staging_copy_bytes == 0;
        self.unique_shared_uma_bytes > 0 && self.private_gpu_bytes == 0 && no_cp
    }

    pub fn register_shared_page(&mut self, page_id: u64, bytes: u64) -> CoreResult<()> {
        if bytes == 0 {
            return Err(bad_layout("shared page physical_bytes == 0"));
        }
        if let Some(&ex) = self.shared_buffers.get(&page_id) {
            return if ex == bytes {
                Ok(())
            } else {
                Err(bad_layout("shared page size mismatch"))
            };
        }
        let next_sh = self.unique_shared_uma_bytes.saturating_add(bytes);
        let total = next_sh.saturating_add(self.private_gpu_bytes);
        if total > self.budget_ceiling_bytes {
            return Err(exhausted("UmaBudgetExceeded: shared allocation"));
        }
        self.shared_buffers.insert(page_id, bytes);
        self.unique_shared_uma_bytes = next_sh;
        self.peak_unique_physical_bytes = self.peak_unique_physical_bytes.max(total);
        Ok(())
    }

    pub fn free_shared_page(&mut self, page_id: u64) -> bool {
        let Some(bytes) = self.shared_buffers.remove(&page_id) else {
            return false;
        };
        self.unique_shared_uma_bytes -= bytes;
        true
    }

    pub fn register_private_buffer(&mut self, priv_id: u64, bytes: u64) -> CoreResult<()> {
        if bytes == 0 || self.private_buffers.contains_key(&priv_id) {
            return Err(bad_layout("invalid StorageModePrivate registration"));
        }
        let next_pr = self.private_gpu_bytes.saturating_add(bytes);
        let total = self.unique_shared_uma_bytes.saturating_add(next_pr);
        if total > self.budget_ceiling_bytes {
            return Err(exhausted("UmaBudgetExceeded: private allocation"));
        }
        self.private_buffers.insert(priv_id, bytes);
        self.private_gpu_bytes = next_pr;
        self.peak_unique_physical_bytes = self.peak_unique_physical_bytes.max(total);
        Ok(())
    }

    pub fn free_private_buffer(&mut self, priv_id: u64) -> bool {
        let Some(bytes) = self.private_buffers.remove(&priv_id) else {
            return false;
        };
        self.private_gpu_bytes -= bytes;
        true
    }

    pub fn record_explicit_blit_copy(&mut self, bytes: u64) {
        self.explicit_blit_copy_bytes += bytes;
    }
    pub fn record_cpu_staging_copy(&mut self, bytes: u64) {
        self.cpu_staging_copy_bytes += bytes;
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetalNativeStreamReceipt {
    pub device_name: String,
    pub hardware_executed: bool,
    pub unique_shared_uma_bytes: u64,
    pub private_gpu_bytes: u64,
    pub explicit_blit_copy_bytes: u64,
    pub cpu_staging_copy_bytes: u64,
    pub peak_unique_physical_bytes: u64,
    pub zero_copy: bool,
    pub in_flight_command_buffers: usize,
    pub max_in_flight_command_buffers: usize,
    pub completed_command_buffers: u64,
    pub gpu_elapsed_ns: u64,
    pub gpu_timestamps_valid: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MetalSharedPageLease {
    pub page_id: u64,
    pub device_epoch: u32,
    pub slot_generation: u64,
    pub physical_bytes: usize,
}

#[derive(Clone, Debug)]
enum SharedPageLifecycle {
    Free,
    HostWritable,
    InFlightGpu(u64, CompletionSet),
}

#[derive(Clone, Debug, PartialEq)]
pub struct MetalDualTapReadoutOutput {
    pub h_state: Vec<f32>,
    pub h_choice: Vec<f32>,
    pub choice_scores: Vec<f32>,
    pub z_state: Vec<f32>,
    pub position_delta: usize,
    pub lm_head_calls: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MetalLinearLoraBwdOutput {
    pub d_x: Vec<f32>,
    pub d_w: Option<Vec<f32>>,
    pub d_lora_a: Vec<f32>,
    pub d_lora_b: Vec<f32>,
    pub d_bias: Option<Vec<f32>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MetalGatedBridgeBwdOutput {
    pub d_base: Vec<f32>,
    pub d_delta: Vec<f32>,
    pub d_u: Vec<f32>,
    pub d_v: Vec<f32>,
    pub d_c: Vec<f32>,
    pub d_gate: f32,
}

/// Command-buffer completion-fenced `StorageModeShared` page pool (`N5`, `V06`).
#[derive(Debug)]
pub struct MetalFencedSharedPagePool {
    device: DeviceId,
    device_epoch: u32,
    pub max_in_flight_command_buffers: usize,
    pub in_flight_command_buffers: usize,
    pub completed_command_buffers: u64,
    signaled_gpu_event_value: u64,
    next_ids: (u64, u64),
    issuer: TicketIssuer,
    tracker: ControllableEventTracker,
    pages: BTreeMap<u64, (usize, u64, SharedPageLifecycle)>,
    pub ledger: MetalUmaMemoryLedger,
}

impl MetalFencedSharedPagePool {
    pub fn new(device: DeviceId, epoch: u32, budget: u64, max_cmd: usize) -> CoreResult<Self> {
        if epoch == 0 || max_cmd == 0 {
            return Err(CoreError::Config("invalid MetalFencedSharedPagePool"));
        }
        Ok(Self {
            device,
            device_epoch: epoch,
            max_in_flight_command_buffers: max_cmd,
            in_flight_command_buffers: 0,
            completed_command_buffers: 0,
            signaled_gpu_event_value: 0,
            next_ids: (1, 1),
            issuer: TicketIssuer::new(TimelineId {
                device,
                generation: epoch,
                queue: 0,
            }),
            tracker: ControllableEventTracker::new(),
            pages: BTreeMap::new(),
            ledger: MetalUmaMemoryLedger::new(budget)?,
        })
    }

    pub fn allocate_and_acquire_shared_page(
        &mut self,
        bytes: usize,
    ) -> CoreResult<MetalSharedPageLease> {
        if bytes == 0 {
            return Err(bad_layout("shared page physical_bytes == 0"));
        }
        let id = self.next_ids.0;
        self.ledger.register_shared_page(id, bytes as u64)?;
        self.next_ids.0 += 1;
        self.pages
            .insert(id, (bytes, 1, SharedPageLifecycle::HostWritable));
        Ok(MetalSharedPageLease {
            page_id: id,
            device_epoch: self.device_epoch,
            slot_generation: 1,
            physical_bytes: bytes,
        })
    }

    pub fn touch_shared_page_gpu_view(&mut self, l: MetalSharedPageLease) -> CoreResult<()> {
        let Some(&(_, g, ref st)) = self.pages.get(&l.page_id) else {
            return Err(bad_layout("unknown page_id"));
        };
        if l.device_epoch != self.device_epoch
            || g != l.slot_generation
            || matches!(st, SharedPageLifecycle::Free)
        {
            return Err(CoreError::DeviceFault {
                device: self.device,
                reason: "stale Metal page lease (V06)",
            });
        }
        self.ledger
            .register_shared_page(l.page_id, l.physical_bytes as u64)
    }

    pub fn register_private_workspace(&mut self, bytes: usize) -> CoreResult<u64> {
        let id = self.next_ids.1;
        self.ledger.register_private_buffer(id, bytes as u64)?;
        self.next_ids.1 += 1;
        Ok(id)
    }

    pub fn free_private_workspace(&mut self, id: u64) -> bool {
        self.ledger.free_private_buffer(id)
    }

    pub fn ensure_cpu_write_permitted(
        &self,
        l: MetalSharedPageLease,
    ) -> Result<(), MetalStreamPageError> {
        let Some(&(_, g, ref st)) = self.pages.get(&l.page_id) else {
            return Err(MetalStreamPageError::UnknownPageId);
        };
        if l.device_epoch != self.device_epoch || g != l.slot_generation {
            return Err(MetalStreamPageError::StaleLeaseCallback);
        }
        match st {
            SharedPageLifecycle::HostWritable => Ok(()),
            SharedPageLifecycle::InFlightGpu(..) => {
                Err(MetalStreamPageError::PageBusyBeforeGpuCompletion)
            }
            SharedPageLifecycle::Free => Err(MetalStreamPageError::StaleLeaseCallback),
        }
    }

    pub fn bind_pages_to_command_buffer(
        &mut self,
        leases: &[MetalSharedPageLease],
        ev: u64,
    ) -> Result<SubmissionTicket, MetalStreamPageError> {
        if ev == 0 || ev <= self.signaled_gpu_event_value {
            return Err(MetalStreamPageError::StaleLeaseCallback);
        }
        if self.in_flight_command_buffers >= self.max_in_flight_command_buffers {
            return Err(MetalStreamPageError::CommandBufferCapExceeded);
        }
        for &l in leases {
            self.ensure_cpu_write_permitted(l)?;
        }
        let tk = self.issuer.issue_next();
        let mut req = CompletionSet::new();
        req.insert_ticket(tk);
        for &l in leases {
            if let Some(e) = self.pages.get_mut(&l.page_id) {
                e.2 = SharedPageLifecycle::InFlightGpu(ev, req.clone());
            }
        }
        self.in_flight_command_buffers += 1;
        Ok(tk)
    }

    pub fn notify_command_buffer_completed(
        &mut self,
        obs_ev: u64,
        tk: SubmissionTicket,
    ) -> CoreResult<()> {
        if obs_ev < self.signaled_gpu_event_value {
            return Err(CoreError::DeviceFault {
                device: self.device,
                reason: "non-monotonic Metal event",
            });
        }
        self.signaled_gpu_event_value = obs_ev;
        self.tracker.advance_completed(tk);
        self.in_flight_command_buffers = self.in_flight_command_buffers.saturating_sub(1);
        self.completed_command_buffers += 1;
        Ok(())
    }

    pub fn release_page_after_completion(
        &mut self,
        l: MetalSharedPageLease,
    ) -> Result<(), MetalStreamPageError> {
        let Some(e) = self.pages.get_mut(&l.page_id) else {
            return Err(MetalStreamPageError::UnknownPageId);
        };
        if l.device_epoch != self.device_epoch || e.1 != l.slot_generation {
            return Err(MetalStreamPageError::StaleLeaseCallback);
        }
        match &e.2 {
            SharedPageLifecycle::Free => return Err(MetalStreamPageError::StaleLeaseCallback),
            SharedPageLifecycle::HostWritable => {}
            SharedPageLifecycle::InFlightGpu(ev, req) => {
                if self.signaled_gpu_event_value < *ev
                    || !matches!(self.tracker.poll(req), Ok(CompletionStatus::Completed))
                {
                    return Err(MetalStreamPageError::PageBusyBeforeGpuCompletion);
                }
            }
        }
        e.2 = SharedPageLifecycle::Free;
        Ok(())
    }

    pub fn reacquire_free_page(
        &mut self,
        page_id: u64,
    ) -> Result<MetalSharedPageLease, MetalStreamPageError> {
        let Some(e) = self.pages.get_mut(&page_id) else {
            return Err(MetalStreamPageError::UnknownPageId);
        };
        if !matches!(e.2, SharedPageLifecycle::Free) {
            return Err(MetalStreamPageError::PageBusyBeforeGpuCompletion);
        }
        (e.1, e.2) = (e.1 + 1, SharedPageLifecycle::HostWritable);
        Ok(MetalSharedPageLease {
            page_id,
            device_epoch: self.device_epoch,
            slot_generation: e.1,
            physical_bytes: e.0,
        })
    }

    pub fn advance_device_epoch(&mut self, next: u32) -> CoreResult<()> {
        if next <= self.device_epoch {
            return Err(CoreError::Config("epoch must increase"));
        }
        if self.in_flight_command_buffers != 0
            || self
                .pages
                .values()
                .any(|(_, _, st)| !matches!(st, SharedPageLifecycle::Free))
        {
            return Err(CoreError::DeviceFault {
                device: self.device,
                reason: "Metal pages/commands active",
            });
        }
        self.device_epoch = next;
        self.issuer = TicketIssuer::new(TimelineId {
            device: self.device,
            generation: next,
            queue: 0,
        });
        Ok(())
    }
}

pub fn cpu_ref_dual_tap_readout_f32(
    h_scr: &[f32],
    u_in: [&[u32]; 3],
    w_in: [&[f32]; 3],
    dims: [usize; 5],
) -> CoreResult<MetalDualTapReadoutOutput> {
    let ([sp, cp, mask], [wc, ps, bs], [b_sz, t_len, hd, kmax, zdim]) = (u_in, w_in, dims);
    let ok = h_scr.len() == b_sz * t_len * hd
        && (sp.len(), cp.len(), mask.len()) == (b_sz, b_sz, b_sz * kmax)
        && (wc.len(), ps.len(), bs.len()) == (kmax * hd, zdim * hd, zdim);
    if dims.contains(&0)
        || !ok
        || (0..b_sz)
            .any(|b| (sp[b] as usize) >= t_len || (cp[b] as usize) >= t_len || sp[b] > cp[b])
    {
        return Err(bad_layout("dual_tap_readout invalid shapes/positions"));
    }
    let (mut h_state, mut h_choice) = (vec![0.0_f32; b_sz * hd], vec![0.0_f32; b_sz * hd]);
    let (mut choice_scores, mut z_state) = (vec![0.0_f32; b_sz * kmax], vec![0.0_f32; b_sz * zdim]);
    for b in 0..b_sz {
        let hs = &h_scr[(b * t_len + sp[b] as usize) * hd..(b * t_len + sp[b] as usize + 1) * hd];
        let hc = &h_scr[(b * t_len + cp[b] as usize) * hd..(b * t_len + cp[b] as usize + 1) * hd];
        h_state[b * hd..(b + 1) * hd].copy_from_slice(hs);
        h_choice[b * hd..(b + 1) * hd].copy_from_slice(hc);
        for k in 0..kmax {
            choice_scores[b * kmax + k] = if mask[b * kmax + k] == 0 {
                -1.0e30_f32
            } else {
                dot_f64(&wc[k * hd..(k + 1) * hd], hc) as f32
            };
        }
        for z in 0..zdim {
            z_state[b * zdim + z] =
                (f64::from(bs[z]) + dot_f64(&ps[z * hd..(z + 1) * hd], hs)) as f32;
        }
    }
    Ok(MetalDualTapReadoutOutput {
        h_state,
        h_choice,
        choice_scores,
        z_state,
        position_delta: 0,
        lm_head_calls: 0,
    })
}

pub fn cpu_ref_metal_rmsnorm_bwd_dx_dgamma_f32(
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
        let inv = 1.0 / (dot_f64(&x[b..b + h], &x[b..b + h]) / (h as f64) + f64::from(eps)).sqrt();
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

pub fn cpu_ref_metal_linear_lora_bwd_f32(
    ins: [&[f32]; 5],
    dims: [usize; 4],
    scaling: f32,
    flags: (bool, bool),
) -> CoreResult<MetalLinearLoraBwdOutput> {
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
    Ok(MetalLinearLoraBwdOutput {
        d_x: to_f32(&dx64),
        d_w,
        d_lora_a,
        d_lora_b,
        d_bias,
    })
}

pub fn cpu_ref_metal_gated_bridge_bwd_f32(
    ins: [&[f32]; 5],
    dims: [usize; 4],
    gate: f32,
) -> CoreResult<MetalGatedBridgeBwdOutput> {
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
    Ok(MetalGatedBridgeBwdOutput {
        d_base: dy.to_vec(),
        d_delta,
        d_u,
        d_v,
        d_c,
        d_gate,
    })
}

pub fn cpu_ref_metal_embedding_scatter_add_f32(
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

pub fn cpu_ref_metal_chunked_ce_lse_bwd_f32(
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

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
type MtlPso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
const fn mtl_2d(w: usize, h: usize) -> MtlSize {
    MtlSize {
        width: if w == 0 { 1 } else { w },
        height: if h == 0 { 1 } else { h },
        depth: 1,
    }
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
fn rd_f32(b: &MtlBuf, n: usize) -> CoreResult<Vec<f32>> {
    read_shared_output_buffer(b, n)
}

// SAFETY: Caller guarantees valid compute encoder, PSO, buffers, and 32-bit parameter slice ABI.
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
unsafe fn encode_step(
    enc: &AnyObject,
    pso: &MtlPso,
    bufs: &[&MtlBuf],
    params: &[u32],
    tg: MtlSize,
    tptg: MtlSize,
) {
    let raw_pso: &ProtocolObject<dyn MTLComputePipelineState> = pso;
    let _: () = unsafe { msg_send![enc, setComputePipelineState: raw_pso] };
    for (i, b) in bufs.iter().enumerate() {
        let raw_b: &ProtocolObject<dyn MTLBuffer> = b;
        let _: () = unsafe { msg_send![enc, setBuffer: raw_b, offset: 0_usize, atIndex: i] };
    }
    let (ptr, len) = (
        params.as_ptr().cast::<c_void>(),
        core::mem::size_of_val(params),
    );
    let _: () = unsafe { msg_send![enc, setBytes: ptr, length: len, atIndex: bufs.len()] };
    let _: () = unsafe { msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg] };
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub struct MetalPendingCommandHandle {
    cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    target_event_value: u64,
    ticket: SubmissionTicket,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub struct MetalNativeStreamSession {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    shared_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    device_name: String,
    psos: [MtlPso; 6],
    dummy_buf: MtlBuf,
    pub pool: MetalFencedSharedPagePool,
    shared_mtl_buffers: BTreeMap<u64, MtlBuf>,
    private_mtl_buffers: BTreeMap<u64, MtlBuf>,
    next_event_target: u64,
    accumulated_gpu_ns: u64,
    gpu_timestamps_valid: bool,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
unsafe impl Send for MetalNativeStreamSession {}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
impl MetalNativeStreamSession {
    pub fn new(budget_bytes: u64, max_cmd: usize) -> CoreResult<Self> {
        let dev = MTLCreateSystemDefaultDevice().ok_or(CoreError::Unsupported("MTLDevice nil"))?;
        let device_name = dev.name().to_string();
        let queue = dev
            .newCommandQueue()
            .ok_or_else(|| fault0("newCommandQueue nil"))?;
        let shared_event = dev
            .newSharedEvent()
            .ok_or_else(|| fault0("newSharedEvent nil"))?;
        let lib = compile_library(&dev, MSL_NATIVE_STREAM_TRAIN_SOURCE)?;
        let [k0, k1, k2, k3, k4, k5] = MSL_NATIVE_STREAM_TRAIN_KERNELS;
        let psos = [
            pipeline_from_library(&dev, &lib, k0)?,
            pipeline_from_library(&dev, &lib, k1)?,
            pipeline_from_library(&dev, &lib, k2)?,
            pipeline_from_library(&dev, &lib, k3)?,
            pipeline_from_library(&dev, &lib, k4)?,
            pipeline_from_library(&dev, &lib, k5)?,
        ];
        let dummy_buf = alloc_shared_buffer(&dev, 16)?;
        let pool = MetalFencedSharedPagePool::new(DeviceId(0), 1, budget_bytes, max_cmd)?;
        Ok(Self {
            device: dev,
            queue,
            shared_event,
            device_name,
            psos,
            dummy_buf,
            pool,
            shared_mtl_buffers: BTreeMap::new(),
            private_mtl_buffers: BTreeMap::new(),
            next_event_target: 1,
            accumulated_gpu_ns: 0,
            gpu_timestamps_valid: false,
        })
    }

    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    #[must_use]
    pub fn receipt(&self) -> MetalNativeStreamReceipt {
        let l = &self.pool.ledger;
        MetalNativeStreamReceipt {
            device_name: self.device_name.clone(),
            hardware_executed: self.pool.completed_command_buffers > 0,
            unique_shared_uma_bytes: l.unique_shared_uma_bytes,
            private_gpu_bytes: l.private_gpu_bytes,
            explicit_blit_copy_bytes: l.explicit_blit_copy_bytes,
            cpu_staging_copy_bytes: l.cpu_staging_copy_bytes,
            peak_unique_physical_bytes: l.peak_unique_physical_bytes,
            zero_copy: l.is_zero_copy(),
            in_flight_command_buffers: self.pool.in_flight_command_buffers,
            max_in_flight_command_buffers: self.pool.max_in_flight_command_buffers,
            completed_command_buffers: self.pool.completed_command_buffers,
            gpu_elapsed_ns: self.accumulated_gpu_ns,
            gpu_timestamps_valid: self.gpu_timestamps_valid,
        }
    }

    pub fn alloc_shared_uma_page(&mut self, byte_len: usize) -> CoreResult<MetalSharedPageLease> {
        let lease = self.pool.allocate_and_acquire_shared_page(byte_len)?;
        let buf = alloc_shared_buffer(&self.device, byte_len).inspect_err(|_| {
            let _ = self.pool.ledger.free_shared_page(lease.page_id);
        })?;
        // SAFETY: Fresh `StorageModeShared` buffer zeroed before GPU touch.
        unsafe { core::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0, byte_len) };
        self.shared_mtl_buffers.insert(lease.page_id, buf);
        Ok(lease)
    }

    pub fn alloc_private_gpu_workspace(&mut self, byte_len: usize) -> CoreResult<u64> {
        let actual = byte_len.max(16);
        let id = self.pool.register_private_workspace(actual)?;
        let Some(buf) = self
            .device
            .newBufferWithLength_options(actual, MTLResourceOptions::StorageModePrivate)
        else {
            let _ = self.pool.free_private_workspace(id);
            return Err(exhausted("StorageModePrivate MTLBuffer alloc failed"));
        };
        self.private_mtl_buffers.insert(id, buf);
        Ok(id)
    }

    pub fn shared_page_f32(&self, l: MetalSharedPageLease) -> Result<&[f32], MetalStreamPageError> {
        self.pool.ensure_cpu_write_permitted(l)?;
        let b = self
            .shared_mtl_buffers
            .get(&l.page_id)
            .ok_or(MetalStreamPageError::UnknownPageId)?;
        // SAFETY: Quiescent `HostWritable` `StorageModeShared` page.
        Ok(unsafe {
            core::slice::from_raw_parts(b.contents().as_ptr().cast::<f32>(), l.physical_bytes / 4)
        })
    }

    pub fn shared_page_f32_mut(
        &mut self,
        l: MetalSharedPageLease,
    ) -> Result<&mut [f32], MetalStreamPageError> {
        self.pool.ensure_cpu_write_permitted(l)?;
        let b = self
            .shared_mtl_buffers
            .get(&l.page_id)
            .ok_or(MetalStreamPageError::UnknownPageId)?;
        // SAFETY: Quiescent `HostWritable` `StorageModeShared` page with `&mut self`.
        Ok(unsafe {
            core::slice::from_raw_parts_mut(
                b.contents().as_ptr().cast::<f32>(),
                l.physical_bytes / 4,
            )
        })
    }

    fn begin_cmd(
        &mut self,
        ls: &[MetalSharedPageLease],
    ) -> Result<MetalPendingCommandHandle, MetalStreamPageError> {
        let ev = self
            .next_event_target
            .max(self.shared_event.signaledValue() + 1);
        self.next_event_target = ev + 1;
        let tk = self.pool.bind_pages_to_command_buffer(ls, ev)?;
        let cb = self
            .queue
            .commandBuffer()
            .ok_or(MetalStreamPageError::CommandBufferCapExceeded)?;
        Ok(MetalPendingCommandHandle {
            cmd_buf: cb,
            target_event_value: ev,
            ticket: tk,
        })
    }

    pub fn blit_shared_and_private(
        &mut self,
        l: MetalSharedPageLease,
        priv_id: u64,
        len: usize,
        to_priv: bool,
    ) -> CoreResult<()> {
        self.pool
            .ensure_cpu_write_permitted(l)
            .map_err(|_| exhausted("page busy"))?;
        let sh = self
            .shared_mtl_buffers
            .get(&l.page_id)
            .ok_or(bad_layout("bad shared page"))?
            .clone();
        let pr = self
            .private_mtl_buffers
            .get(&priv_id)
            .ok_or(bad_layout("bad private id"))?
            .clone();
        if len == 0 || len > sh.length() || len > pr.length() {
            return Err(bad_layout("blit copy out of bounds"));
        }
        let pend = self.begin_cmd(&[l]).map_err(|_| exhausted("cmd cap"))?;
        // SAFETY: Valid `MTLCommandBuffer`; `blitCommandEncoder` returns autoreleased encoder.
        let blit: Option<Retained<AnyObject>> =
            unsafe { msg_send![&*pend.cmd_buf, blitCommandEncoder] };
        let blit = blit.ok_or_else(|| fault0("blitCommandEncoder nil"))?;
        let (src_b, dst_b) = if to_priv { (&*sh, &*pr) } else { (&*pr, &*sh) };
        // SAFETY: Valid `MTLBuffer` pairs kept alive past `waitUntilCompleted`.
        unsafe {
            let _: () = msg_send![&*blit, copyFromBuffer: src_b, sourceOffset: 0_usize, toBuffer: dst_b, destinationOffset: 0_usize, size: len];
            let _: () = msg_send![&*blit, endEncoding];
        }
        self.pool.ledger.record_explicit_blit_copy(len as u64);
        self.commit_and_wait_pending(pend)?;
        let _ = self.release_and_reacquire_page(l);
        Ok(())
    }

    pub fn stage_in_flight_rmsnorm_dx_on_shared_pages(
        &mut self,
        ls: [MetalSharedPageLease; 6],
        m: usize,
        h: usize,
        eps: f32,
    ) -> Result<MetalPendingCommandHandle, MetalStreamPageError> {
        for l in ls {
            let _ = self.pool.touch_shared_page_gpu_view(l);
        }
        let pend = self.begin_cmd(&ls)?;
        // SAFETY: Creates compute command encoder on `pend.cmd_buf`.
        let enc: Option<Retained<AnyObject>> =
            unsafe { msg_send![&*pend.cmd_buf, computeCommandEncoder] };
        let enc = enc.ok_or(MetalStreamPageError::CommandBufferCapExceeded)?;
        let sb = &self.shared_mtl_buffers;
        let bufs = [
            &sb[&ls[0].page_id],
            &sb[&ls[1].page_id],
            &sb[&ls[3].page_id],
            &sb[&ls[2].page_id],
            &sb[&ls[4].page_id],
            &sb[&ls[5].page_id],
        ];
        let (mu, hu, eb) = (m as u32, h as u32, eps.to_bits());
        for (ph, tg) in [(0_u32, m), (1_u32, h.div_ceil(256))] {
            let p = [mu, hu, eb, ph, 0, 0, 0, 0];
            // SAFETY: Buffers and 8-word params ABI match `metal_tv26_rmsnorm_bwd_dx_dgamma_f32`.
            unsafe {
                encode_step(
                    &enc,
                    &self.psos[1],
                    &bufs,
                    &p,
                    mtl_2d(tg, 1),
                    mtl_2d(256, 1),
                )
            };
        }
        // SAFETY: Ends compute encoding cleanly before signal/commit.
        let _: () = unsafe { msg_send![&*enc, endEncoding] };
        Ok(pend)
    }

    pub fn commit_and_wait_pending(&mut self, p: MetalPendingCommandHandle) -> CoreResult<()> {
        let t0 = Instant::now();
        p.cmd_buf.encodeSignalEvent_value(
            ProtocolObject::from_ref(&*self.shared_event),
            p.target_event_value,
        );
        p.cmd_buf.commit();
        p.cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&p.cmd_buf)?;
        let obs = self.shared_event.signaledValue();
        if obs < p.target_event_value {
            return Err(fault0("MTLSharedEvent lagging"));
        }
        // SAFETY: Reading `GPUStartTime` and `GPUEndTime` after `waitUntilCompleted`.
        let (gs, ge): (f64, f64) = unsafe {
            (
                msg_send![&*p.cmd_buf, GPUStartTime],
                msg_send![&*p.cmd_buf, GPUEndTime],
            )
        };
        if ge > gs && gs > 0.0 && ge.is_finite() {
            self.gpu_timestamps_valid = true;
            self.accumulated_gpu_ns += ((ge - gs) * 1.0e9) as u64;
        } else {
            self.accumulated_gpu_ns += t0.elapsed().as_nanos() as u64;
        }
        self.pool.notify_command_buffer_completed(obs, p.ticket)
    }

    pub fn release_and_reacquire_page(
        &mut self,
        l: MetalSharedPageLease,
    ) -> Result<MetalSharedPageLease, MetalStreamPageError> {
        self.pool.release_page_after_completion(l)?;
        self.pool.reacquire_free_page(l.page_id)
    }

    pub fn exec_dual_tap_readout_gpu(
        &mut self,
        h_scr: &[f32],
        u_in: [&[u32]; 3],
        w_in: [&[f32]; 3],
        dims: [usize; 5],
    ) -> CoreResult<MetalDualTapReadoutOutput> {
        let _ = cpu_ref_dual_tap_readout_f32(h_scr, u_in, w_in, dims)?;
        let [b_sz, _t, hd, km, zd] = dims;
        let [bu, tu, hu, ku, zu] = dims.map(|x| x as u32);
        let fi = self.bufs_f32(&[h_scr, w_in[0], w_in[1], w_in[2]])?;
        let (u0, u1, u2) = (
            self.new_temp_buf(u_in[0])?,
            self.new_temp_buf(u_in[1])?,
            self.new_temp_buf(u_in[2])?,
        );
        let outs = self.outs_f32(&[b_sz * hd, b_sz * hd, b_sz * km, b_sz * zd])?;
        let p = [bu, tu, hu, ku, zu, 0, 0, 0];
        let bufs = [
            &fi[0], &u0, &u1, &fi[1], &u2, &fi[2], &fi[3], &outs[0], &outs[1], &outs[2], &outs[3],
        ];
        self.run_1d(0, &bufs, &p, (b_sz * (2 * hd + km + zd)).div_ceil(256))?;
        Ok(MetalDualTapReadoutOutput {
            h_state: rd_f32(&outs[0], b_sz * hd)?,
            h_choice: rd_f32(&outs[1], b_sz * hd)?,
            choice_scores: rd_f32(&outs[2], b_sz * km)?,
            z_state: rd_f32(&outs[3], b_sz * zd)?,
            position_delta: 0,
            lm_head_calls: 0,
        })
    }

    pub fn exec_linear_lora_bwd_gpu(
        &mut self,
        ins: [&[f32]; 5],
        dims: [usize; 4],
        sc: f32,
        flags: (bool, bool),
    ) -> CoreResult<MetalLinearLoraBwdOutput> {
        let ([x, w, la, lb, dy], [m, id, od, rk], (c_dw, c_db)) = (ins, dims, flags);
        let ok = x.len() == m * id
            && w.len() == id * od
            && dy.len() == m * od
            && la.len() == id * rk
            && lb.len() == rk * od;
        if [m, id, od].contains(&0) || !sc.is_finite() || !ok {
            return Err(bad_layout("linear_lora_bwd invalid shapes"));
        }
        let ib = self.bufs_f32(&[x, w, la, lb, dy])?;
        let (odx, odw) = (self.out_f32(m * id)?, self.opt_out(c_dw, id * od)?);
        let (oda, odb, odbi) = (
            self.opt_out(rk > 0, id * rk)?,
            self.opt_out(rk > 0, rk * od)?,
            self.opt_out(c_db, od)?,
        );
        let n_thr =
            m * id + usize::from(c_dw) * id * od + id * rk + rk * od + usize::from(c_db) * od;
        let [mu, iu, ou, ru] = dims.map(|v| v as u32);
        let p = [
            mu,
            iu,
            ou,
            ru,
            sc.to_bits(),
            u32::from(c_dw) | (u32::from(c_db) << 1),
            0,
            0,
        ];
        let bufs = [
            &ib[0], &ib[1], &ib[2], &ib[3], &ib[4], &odx, &odw, &oda, &odb, &odbi,
        ];
        self.run_1d(2, &bufs, &p, n_thr.div_ceil(256))?;
        Ok(MetalLinearLoraBwdOutput {
            d_x: rd_f32(&odx, m * id)?,
            d_w: c_dw.then(|| rd_f32(&odw, id * od)).transpose()?,
            d_lora_a: if rk > 0 {
                rd_f32(&oda, id * rk)?
            } else {
                Vec::new()
            },
            d_lora_b: if rk > 0 {
                rd_f32(&odb, rk * od)?
            } else {
                Vec::new()
            },
            d_bias: c_db.then(|| rd_f32(&odbi, od)).transpose()?,
        })
    }

    pub fn exec_gated_bridge_bwd_gpu(
        &mut self,
        ins: [&[f32]; 5],
        dims: [usize; 4],
        gate: f32,
    ) -> CoreResult<MetalGatedBridgeBwdOutput> {
        let ([delta, u, v, c, dy], [m, id, rk, od]) = (ins, dims);
        let ok = delta.len() == m * id
            && u.len() == od * rk
            && v.len() == rk * id
            && c.len() == od
            && dy.len() == m * od;
        if dims.contains(&0) || !gate.is_finite() || !ok {
            return Err(bad_layout("gated_bridge_bwd invalid shapes"));
        }
        let ib = self.bufs_f32(&[delta, u, v, c, dy])?;
        let outs = self.outs_f32(&[m * od, m * id, od * rk, rk * id, od, 4])?;
        let [mu, iu, ru, ou] = dims.map(|v| v as u32);
        let p = [mu, iu, ru, ou, gate.to_bits(), 0, 0, 0];
        let bufs = [
            &ib[0], &ib[1], &ib[2], &ib[3], &ib[4], &outs[0], &outs[1], &outs[2], &outs[3],
            &outs[4], &outs[5],
        ];
        self.run_1d(3, &bufs, &p, 1 + ((m + rk) * (od + id) + od).div_ceil(256))?;
        Ok(MetalGatedBridgeBwdOutput {
            d_base: rd_f32(&outs[0], m * od)?,
            d_delta: rd_f32(&outs[1], m * id)?,
            d_u: rd_f32(&outs[2], od * rk)?,
            d_v: rd_f32(&outs[3], rk * id)?,
            d_c: rd_f32(&outs[4], od)?,
            d_gate: rd_f32(&outs[5], 1)?[0],
        })
    }

    pub fn exec_embedding_scatter_add_gpu(
        &mut self,
        tids: &[i32],
        d_out: &[f32],
        vocab: usize,
        h: usize,
    ) -> CoreResult<Vec<f32>> {
        if tids.is_empty()
            || vocab == 0
            || h == 0
            || d_out.len() != tids.len() * h
            || tids.iter().any(|&t| t >= 0 && (t as usize) >= vocab)
        {
            return Err(bad_layout("embed_scatter_add invalid args"));
        }
        let (bt, bd, nb) = (
            self.new_temp_buf(tids)?,
            self.new_temp_buf(d_out)?,
            vocab * h * 4,
        );
        let out = alloc_shared_buffer(&self.device, nb)?;
        // SAFETY: Zero-initialize output embedding table before accumulation.
        unsafe { core::ptr::write_bytes(out.contents().as_ptr().cast::<u8>(), 0, nb) };
        let p = [tids.len() as u32, vocab as u32, h as u32, 0];
        self.run_pso(
            4,
            &[&bt, &bd, &out],
            &p,
            mtl_2d(h.div_ceil(64), tids.len()),
            mtl_2d(64, 1),
        )?;
        rd_f32(&out, vocab * h)
    }

    pub fn exec_chunked_ce_lse_bwd_gpu(
        &mut self,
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
            return Err(bad_layout("chunked_ce invalid args"));
        }
        let cvs: Vec<usize> = chunks.iter().map(|ch| ch.len() / m).collect();
        let (tv, cb) = (cvs.iter().sum::<usize>(), self.bufs_f32(chunks)?);
        let gb: Vec<MtlBuf> = chunks
            .iter()
            .map(|ch| self.out_f32(ch.len()))
            .collect::<CoreResult<_>>()?;
        let bt = self.new_temp_buf(targets)?;
        let scr = self.bufs_f32(&[&vec![-1.0e30_f32; m], &vec![0.0_f32; m], &vec![0.0_f32; m]])?;
        let bl = self.out_f32(m)?;
        let (mu, tvu, ib) = (m as u32, tv as u32, igd.to_bits());
        for ph in [0_u32, 1_u32] {
            let mut off = 0_usize;
            for (i, &cv) in cvs.iter().enumerate() {
                let p = [mu, tvu, off as u32, cv as u32, ib, ph, 0, 0];
                let bufs = [&cb[i], &bt, &scr[0], &scr[1], &scr[2], &gb[i], &bl];
                self.run_1d(5, &bufs, &p, m)?;
                off += cv;
            }
        }
        let grads = gb
            .iter()
            .enumerate()
            .map(|(i, b)| rd_f32(b, m * cvs[i]))
            .collect::<CoreResult<_>>()?;
        Ok((rd_f32(&bl, m)?, grads))
    }

    fn bufs_f32(&self, slices: &[&[f32]]) -> CoreResult<Vec<MtlBuf>> {
        slices.iter().map(|s| self.new_temp_buf(s)).collect()
    }
    fn outs_f32(&self, lens: &[usize]) -> CoreResult<Vec<MtlBuf>> {
        lens.iter().map(|&n| self.out_f32(n)).collect()
    }
    fn out_f32(&self, elems: usize) -> CoreResult<MtlBuf> {
        alloc_shared_buffer(&self.device, (elems * 4).max(16))
    }
    fn opt_out(&self, en: bool, elems: usize) -> CoreResult<MtlBuf> {
        if en {
            self.out_f32(elems)
        } else {
            Ok(self.dummy_buf.clone())
        }
    }

    fn new_temp_buf<T: Copy>(&self, vals: &[T]) -> CoreResult<MtlBuf> {
        let nb = core::mem::size_of_val(vals);
        let buf = alloc_shared_buffer(&self.device, nb.max(16))?;
        if nb > 0 {
            // SAFETY: `buf` has `length >= nb` and `T: Copy`.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    vals.as_ptr().cast::<u8>(),
                    buf.contents().as_ptr().cast::<u8>(),
                    nb,
                )
            };
        }
        Ok(buf)
    }

    fn run_1d(&mut self, idx: usize, bufs: &[&MtlBuf], p: &[u32], n_tg: usize) -> CoreResult<()> {
        self.run_pso(idx, bufs, p, mtl_2d(n_tg, 1), mtl_2d(256, 1))
    }

    fn run_pso(
        &mut self,
        idx: usize,
        bufs: &[&MtlBuf],
        p: &[u32],
        tg: MtlSize,
        tptg: MtlSize,
    ) -> CoreResult<()> {
        let pend = self
            .begin_cmd(&[])
            .map_err(|_| exhausted("Metal command cap"))?;
        // SAFETY: Creates compute command encoder on `pend.cmd_buf`.
        let enc: Option<Retained<AnyObject>> =
            unsafe { msg_send![&*pend.cmd_buf, computeCommandEncoder] };
        let enc = enc.ok_or_else(|| fault0("computeCommandEncoder nil"))?;
        // SAFETY: All buffers and stack params outlive `commit_and_wait_pending`.
        unsafe {
            encode_step(&enc, &self.psos[idx], bufs, p, tg, tptg);
            let _: () = msg_send![&*enc, endEncoding];
        }
        self.commit_and_wait_pending(pend)
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
#[derive(Debug)]
pub struct MetalPendingCommandHandle;

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
#[derive(Debug)]
pub struct MetalNativeStreamSession;

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
impl MetalNativeStreamSession {
    pub fn new(_budget_bytes: u64, _max_cmd: usize) -> CoreResult<Self> {
        Err(CoreError::Unsupported(
            "MetalNativeStreamSession requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn uma_ledger_and_fenced_pool_enforce_single_count_zero_copy_n5_fence_and_v06_epochs() {
        let mut pool = MetalFencedSharedPagePool::new(DeviceId(0), 1, 1024, 2).unwrap();
        let p1 = pool.allocate_and_acquire_shared_page(512).unwrap();
        pool.touch_shared_page_gpu_view(p1).unwrap();
        assert!(
            pool.ledger.unique_shared_uma_bytes == 512
                && pool.ledger.peak_unique_physical_bytes == 512
        );
        assert!(pool.ledger.is_zero_copy() && pool.allocate_and_acquire_shared_page(600).is_err());
        let tk1 = pool.bind_pages_to_command_buffer(&[p1], 1).unwrap();
        assert_eq!(
            pool.ensure_cpu_write_permitted(p1),
            Err(MetalStreamPageError::PageBusyBeforeGpuCompletion)
        );
        assert_eq!(
            pool.release_page_after_completion(p1),
            Err(MetalStreamPageError::PageBusyBeforeGpuCompletion)
        );
        let tk2 = pool.bind_pages_to_command_buffer(&[], 2).unwrap();
        assert_eq!(
            pool.bind_pages_to_command_buffer(&[], 3),
            Err(MetalStreamPageError::CommandBufferCapExceeded)
        );
        pool.notify_command_buffer_completed(1, tk1).unwrap();
        pool.notify_command_buffer_completed(2, tk2).unwrap();
        pool.release_page_after_completion(p1).unwrap();
        let p1_g2 = pool.reacquire_free_page(p1.page_id).unwrap();
        assert_eq!(p1_g2.slot_generation, 2);
        assert_eq!(
            pool.release_page_after_completion(p1),
            Err(MetalStreamPageError::StaleLeaseCallback)
        );
        pool.release_page_after_completion(p1_g2).unwrap();
        pool.advance_device_epoch(2).unwrap();
        let _ = pool.reacquire_free_page(p1.page_id).unwrap();
        assert_eq!(
            pool.release_page_after_completion(p1_g2),
            Err(MetalStreamPageError::StaleLeaseCallback)
        );
        pool.ledger.record_cpu_staging_copy(64);
        assert!(!pool.ledger.is_zero_copy() && pool.ledger.cpu_staging_copy_bytes == 64);
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    fn close(a: &[f32], b: &[f32], tag: &str) {
        assert_eq!(a.len(), b.len(), "{tag}: len");
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            assert!(
                x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-5 + 1e-4 * y.abs(),
                "{tag}[{i}] {x} != {y}"
            );
        }
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn live_apple_metal_gpu_verifies_dual_tap_all_five_vjps_shared_page_fence_and_uma_ledger() {
        let req_live = std::env::var_os("TV26_REQUIRE_LIVE_METAL").is_some();
        let (probe_ok, _) = crate::metal_device_receipt::probe_live_metal_device();
        let sv = |n: usize, f: f32, s: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32) * f).sin() * s).collect()
        };
        let cv = |n: usize, f: f32, s: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32) * f).cos() * s).collect()
        };
        let mut sess = match MetalNativeStreamSession::new(64 << 20, 2) {
            Ok(s) => s,
            Err(CoreError::Unsupported(_)) if !req_live && !probe_ok => return,
            Err(e) => panic!("MetalNativeStreamSession::new failed: {e:?}"),
        };
        assert!(!req_live || probe_ok, "live Apple Metal GPU required");
        assert!(!sess.device_name().trim().is_empty());

        let (m, h, eps) = (4_usize, 19_usize, 1e-5_f32);
        let (x_d, dy_d) = (sv(m * h, 0.13, 1.4), cv(m * h, 0.29, 0.8));
        let g_d: Vec<f32> = (0..h).map(|i| 0.75 + (i as f32) * 0.03).collect();
        let lens = [x_d.len(), g_d.len(), dy_d.len(), m, x_d.len(), g_d.len()];
        let pgs = lens.map(|n| sess.alloc_shared_uma_page(n * 4).unwrap());
        sess.shared_page_f32_mut(pgs[0])
            .unwrap()
            .copy_from_slice(&x_d);
        sess.shared_page_f32_mut(pgs[1])
            .unwrap()
            .copy_from_slice(&g_d);
        sess.shared_page_f32_mut(pgs[2])
            .unwrap()
            .copy_from_slice(&dy_d);

        let pend = sess
            .stage_in_flight_rmsnorm_dx_on_shared_pages(pgs, m, h, eps)
            .unwrap();
        assert_eq!(
            sess.shared_page_f32_mut(pgs[0]).unwrap_err(),
            MetalStreamPageError::PageBusyBeforeGpuCompletion
        );
        assert_eq!(
            sess.release_and_reacquire_page(pgs[0]),
            Err(MetalStreamPageError::PageBusyBeforeGpuCompletion)
        );
        sess.commit_and_wait_pending(pend).unwrap();
        let zc = sess.receipt();
        let exp_uma = (lens.iter().sum::<usize>() * 4) as u64;
        assert!(zc.hardware_executed && zc.zero_copy && zc.explicit_blit_copy_bytes == 0);
        assert!(
            zc.cpu_staging_copy_bytes == 0
                && (!zc.gpu_timestamps_valid || zc.gpu_elapsed_ns > 0)
                && (!req_live || zc.gpu_elapsed_ns > 0)
                && zc.unique_shared_uma_bytes == exp_uma
        );

        let _ = sess.release_and_reacquire_page(pgs[0]).unwrap();
        assert_eq!(
            sess.shared_page_f32_mut(pgs[0]).unwrap_err(),
            MetalStreamPageError::StaleLeaseCallback
        );
        for p in [pgs[1], pgs[2], pgs[3]] {
            let _ = sess.release_and_reacquire_page(p).unwrap();
        }
        let dx_r = sess.release_and_reacquire_page(pgs[4]).unwrap();
        let dg_r = sess.release_and_reacquire_page(pgs[5]).unwrap();
        let (gpu_dx, gpu_dg) = (
            sess.shared_page_f32(dx_r).unwrap().to_vec(),
            sess.shared_page_f32(dg_r).unwrap().to_vec(),
        );
        let (ref_dx, ref_dg) =
            cpu_ref_metal_rmsnorm_bwd_dx_dgamma_f32(&x_d, &g_d, &dy_d, m, h, eps).unwrap();
        close(&gpu_dx, &ref_dx, "rms_dx");
        close(&gpu_dg, &ref_dg, "rms_dg");

        let pid = sess
            .alloc_private_gpu_workspace(dx_r.physical_bytes)
            .unwrap();
        sess.blit_shared_and_private(dx_r, pid, dx_r.physical_bytes, true)
            .unwrap();
        let br = sess.receipt();
        assert!(!br.zero_copy && br.explicit_blit_copy_bytes == dx_r.physical_bytes as u64);
        assert_eq!(br.private_gpu_bytes, dx_r.physical_bytes as u64);

        let td = [2_usize, 6, 12, 5, 7];
        let mut h_scr = sv(144, 0.17, 1.0);
        let (sp, cp, mask) = ([1_u32, 2], [4_u32, 5], [1_u32, 0, 1, 1, 0, 0, 1, 1, 0, 1]);
        let (wc, ps, bs) = (cv(60, 0.11, 1.0), sv(84, 0.07, 1.0), sv(7, 0.21, 0.1));
        let (u_ok, u_bad, w_in) = (
            [&sp[..], &cp, &mask],
            [&sp[..], &[4, 6], &mask],
            [&wc[..], &ps, &bs],
        );
        assert!(
            sess.exec_dual_tap_readout_gpu(&h_scr, u_bad, w_in, td)
                .is_err()
        );
        let t1 = sess
            .exec_dual_tap_readout_gpu(&h_scr, u_ok, w_in, td)
            .unwrap();
        let tr = cpu_ref_dual_tap_readout_f32(&h_scr, u_ok, w_in, td).unwrap();
        assert!(t1.position_delta == 0 && t1.lm_head_calls == 0);
        close(&t1.h_state, &tr.h_state, "tap_hs");
        close(&t1.h_choice, &tr.h_choice, "tap_hc");
        close(&t1.z_state, &tr.z_state, "tap_zs");
        close(&t1.choice_scores, &tr.choice_scores, "tap_cs");
        for v in &mut h_scr[48..60] {
            *v += 2.5;
        }
        let t2 = sess
            .exec_dual_tap_readout_gpu(&h_scr, u_ok, w_in, td)
            .unwrap();
        assert!(
            t1.h_state == t2.h_state
                && t1.z_state == t2.z_state
                && t1.choice_scores != t2.choice_scores
        );

        let ld = [5_usize, 14, 9, 4];
        let (lx, lw, la, lb, ldy) = (
            sv(70, 0.19, 1.0),
            cv(126, 0.23, 0.5),
            sv(56, 0.31, 0.4),
            cv(36, 0.37, 0.4),
            sv(45, 0.41, 0.9),
        );
        let lin_in = [&lx[..], &lw, &la, &lb, &ldy];
        let gl = sess
            .exec_linear_lora_bwd_gpu(lin_in, ld, 2.0, (true, true))
            .unwrap();
        let rl = cpu_ref_metal_linear_lora_bwd_f32(lin_in, ld, 2.0, (true, true)).unwrap();
        close(&gl.d_x, &rl.d_x, "lora_dx");
        close(
            gl.d_w.as_ref().unwrap(),
            rl.d_w.as_ref().unwrap(),
            "lora_dw",
        );
        close(&gl.d_lora_a, &rl.d_lora_a, "lora_da");
        close(&gl.d_lora_b, &rl.d_lora_b, "lora_db");
        close(
            gl.d_bias.as_ref().unwrap(),
            rl.d_bias.as_ref().unwrap(),
            "lora_dbi",
        );
        let gf = sess
            .exec_linear_lora_bwd_gpu(lin_in, ld, 2.0, (false, false))
            .unwrap();
        assert!(gf.d_w.is_none());
        close(&gf.d_x, &rl.d_x, "lora_frz");

        let b_d = [4_usize, 11, 3, 8];
        let (bd, bu, bv, bc, bdy) = (
            cv(44, 0.17, 1.0),
            sv(24, 0.21, 0.7),
            cv(33, 0.27, 0.6),
            sv(8, 0.13, 0.2),
            cv(32, 0.33, 0.9),
        );
        let br_in = [&bd[..], &bu, &bv, &bc, &bdy];
        for gv in [0.0_f32, -0.65_f32] {
            let gb = sess.exec_gated_bridge_bwd_gpu(br_in, b_d, gv).unwrap();
            let rb = cpu_ref_metal_gated_bridge_bwd_f32(br_in, b_d, gv).unwrap();
            assert!(gv != 0.0 || gb.d_gate.abs() > 1e-2);
            close(&[gb.d_gate], &[rb.d_gate], "br_dg");
            close(&gb.d_base, &rb.d_base, "br_db");
            close(&gb.d_delta, &rb.d_delta, "br_dd");
            close(&gb.d_u, &rb.d_u, "br_du");
            close(&gb.d_v, &rb.d_v, "br_dv");
            close(&gb.d_c, &rb.d_c, "br_dc");
        }

        let tids = [3_i32, 1, 3, -1, 0, 3, 1];
        let ed = sv(tids.len() * 17, 0.23, 1.0);
        let ge = sess
            .exec_embedding_scatter_add_gpu(&tids, &ed, 6, 17)
            .unwrap();
        close(
            &ge,
            &cpu_ref_metal_embedding_scatter_add_f32(&tids, &ed, 6, 17).unwrap(),
            "emb",
        );

        let fl_in = sv(4 * 73, 0.19, 2.3);
        let ct = [5_i32, -1, 41, 71];
        let sp_c = |st: usize, ln: usize| -> Vec<f32> {
            (0..4)
                .flat_map(|r| fl_in[r * 73 + st..r * 73 + st + ln].iter().copied())
                .collect()
        };
        let (c0, c1, c2) = (sp_c(0, 29), sp_c(29, 29), sp_c(58, 15));
        let (cl, cg) = sess
            .exec_chunked_ce_lse_bwd_gpu(&[&c0, &c1, &c2], &ct, 4, 1.0 / 3.0)
            .unwrap();
        let (rl2, rg2) =
            cpu_ref_metal_chunked_ce_lse_bwd_f32(&[&fl_in], &ct, 4, 1.0 / 3.0).unwrap();
        close(&cl, &rl2, "ce_l");
        for r in 0..4 {
            let st: Vec<f32> = cg[0][r * 29..(r + 1) * 29]
                .iter()
                .chain(&cg[1][r * 29..(r + 1) * 29])
                .chain(&cg[2][r * 15..(r + 1) * 15])
                .copied()
                .collect();
            close(&st, &rg2[0][r * 73..(r + 1) * 73], "ce_g");
        }
    }
}
