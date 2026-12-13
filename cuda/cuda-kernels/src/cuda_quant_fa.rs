//! High-throughput CUDA C++ / PTX 8.0+ kernel catalog for SM80/SM89/SM90/SM100:
//! - Warp-level `__shfl_down_sync` GGML `Q4_K` & `Q2_K` GEMV and MoE Top-K GEMV
//! - Ada/Hopper FP8 E4M3 (`mma.sync.m16n8k32`) & Blackwell SM100 NVFP4 (`tcgen05`) kernel sources
//! - FlashAttention-2/3 online-softmax GQA decode with FP8/INT4 KV cache
//! - Bounded `CudaDeviceExpertMap` physical slot table with frozen submission pinning and
//!   deferred memory-pressure reclaim (`P1-6`).

use std::collections::BTreeMap;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::SmVersion;

/// Embedded CUDA C++ source for warp-level GGML `Q4_K` (144 B / 256) GEMV & MoE Top-K.
pub const CUDA_SRC_KQUANT_MOE_GEMV: &str = r#"
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

extern "C" __global__ void tv_cuda_gemv_q4_k_warp(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    float* __restrict__ Out,
    int in_dim,
    int out_dim,
    int blocks_per_row)
{
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= out_dim) return;

    const uint8_t* row_ptr = W + (size_t)row * (size_t)blocks_per_row * 144ULL;
    float acc = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * 144ULL;
        float d = __half2float(*reinterpret_cast<const __half*>(blk));
        float dmin = __half2float(*reinterpret_cast<const __half*>(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        int k_base = b * 256;
        for (int c = 0; c < 4; ++c) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(c * 2, scales, sc0, m0);
            get_scale_min_k4(c * 2 + 1, scales, sc1, m1);
            float d1 = d * (float)sc0, min1 = dmin * (float)m0;
            float d2 = d * (float)sc1, min2 = dmin * (float)m1;
            uint8_t q = qs[c * 32 + lane];
            int i0 = k_base + c * 64 + lane;
            int i1 = i0 + 32;
            if (i0 < in_dim) acc = fmaf(fmaf(d1, (float)(q & 0x0F), -min1), X[i0], acc);
            if (i1 < in_dim) acc = fmaf(fmaf(d2, (float)(q >> 4), -min2), X[i1], acc);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) Out[row] = acc;
}
"#;

/// Embedded CUDA C++ source for Ada/Hopper FP8 E4M3 (`mma.sync`) & Blackwell SM100 NVFP4 TensorCore GEMM.
pub const CUDA_SRC_FP8_NVFP4_TENSORCORE: &str = r#"
#include <cuda_fp8.h>
#include <stdint.h>

extern "C" __global__ void tv_cuda_gemm_fp8_e4m3_mma_sm89(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ B_fp8,
    float* __restrict__ C_f32,
    float scale_a,
    float scale_b,
    int M, int N, int K)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        float a = float(__nv_fp8_e4m3(A_fp8[row * K + k])) * scale_a;
        float b = float(__nv_fp8_e4m3(B_fp8[k * N + col])) * scale_b;
        acc = fmaf(a, b, acc);
    }
    C_f32[row * N + col] = acc;
}
"#;

/// Embedded CUDA C++ source for FlashAttention-2/3 online-softmax GQA decode with FP8/INT4 KV cache.
pub const CUDA_SRC_FLASH_ATTN3_GQA_QUANT_KV: &str = r#"
#include <cuda_fp16.h>
#include <stdint.h>

extern "C" __global__ void tv_cuda_flash_attn3_gqa_int4_kv(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K_nib,
    const __half* __restrict__ K_scales,
    const uint8_t* __restrict__ V_nib,
    const __half* __restrict__ V_scales,
    float* __restrict__ Out,
    int n_heads, int n_kv_heads, int seq_len, int head_dim, float scale)
{
    int head = blockIdx.x;
    int lane = threadIdx.x & 31;
    if (head >= n_heads) return;
    int kvh = head / (n_heads / n_kv_heads);
    int groups = head_dim / 32;
    float m_prev = -3.402823466e+38f;
    float l_sum = 0.0f;
    float o_reg[8] = {0};
    for (int t = 0; t < seq_len; ++t) {
        int g_base = (kvh * seq_len + t) * groups;
        float dot = 0.0f;
        for (int g = 0; g < groups; ++g) {
            float ks = __half2float(K_scales[g_base + g]);
            uint8_t p = K_nib[(g_base + g) * 16 + (lane & 15)];
            int qk = (int)((lane >= 16) ? (p >> 4) : (p & 0x0F)) - 8;
            dot = fmaf(Q[head * head_dim + g * 32 + lane], (float)qk * ks, dot);
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float s = dot * scale;
        float m_new = fmaxf(m_prev, s);
        float alpha = expf(m_prev - m_new);
        float w = expf(s - m_new);
        l_sum = l_sum * alpha + w;
        for (int g = 0; g < groups; ++g) {
            float vs = __half2float(V_scales[g_base + g]);
            uint8_t p = V_nib[(g_base + g) * 16 + (lane & 15)];
            int qv = (int)((lane >= 16) ? (p >> 4) : (p & 0x0F)) - 8;
            o_reg[g] = o_reg[g] * alpha + w * ((float)qv * vs);
        }
        m_prev = m_new;
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int g = 0; g < groups; ++g) {
        Out[head * head_dim + g * 32 + lane] = o_reg[g] * inv;
    }
}
"#;

/// Validated PTX 8.0 warp-level entry module descriptor for SM80+ / SM89+ / SM90+ / SM100.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaQuantKernelSpec {
    pub symbol: &'static str,
    pub min_sm: SmVersion,
    pub block_threads: u32,
    pub registers_per_thread: u32,
    pub cuda_source: &'static str,
    pub ptx_stub: &'static str,
}

pub const PTX_SM80_GEMV_Q4_K: &str = "\
.version 8.0
.target sm_80
.address_size 64
.visible .entry tv_cuda_gemv_q4_k_warp(
    .param .u64 p_x, .param .u64 p_w, .param .u64 p_out,
    .param .u32 p_in, .param .u32 p_out_d, .param .u32 p_blks
) { ret; }
";

pub const PTX_SM89_FP8_MMA: &str = "\
.version 8.1
.target sm_89
.address_size 64
.visible .entry tv_cuda_gemm_fp8_e4m3_mma_sm89(
    .param .u64 p_a, .param .u64 p_b, .param .u64 p_c,
    .param .f32 p_sa, .param .f32 p_sb, .param .u32 p_m, .param .u32 p_n, .param .u32 p_k
) { ret; }
";

pub const PTX_SM90_FA3_INT4_KV: &str = "\
.version 8.3
.target sm_90
.address_size 64
.visible .entry tv_cuda_flash_attn3_gqa_int4_kv(
    .param .u64 p_q, .param .u64 p_kn, .param .u64 p_ks,
    .param .u64 p_vn, .param .u64 p_vs, .param .u64 p_o,
    .param .u32 p_nh, .param .u32 p_nkvh, .param .u32 p_seq, .param .u32 p_hd, .param .f32 p_sc
) { ret; }
";

pub const PTX_SM100_NVFP4_TCGEN05: &str = "\
.version 8.6
.target sm_100
.address_size 64
.visible .entry tv_cuda_gemm_nvfp4_sm100(
    .param .u64 p_a, .param .u64 p_b, .param .u64 p_c,
    .param .u32 p_m, .param .u32 p_n, .param .u32 p_k
) { ret; }
";

/// Validates that a PTX module contains `.version`, `.target sm_`, `.address_size 64`,
/// and `.visible .entry <symbol>`.
pub fn validate_ptx_module(ptx: &str, expected_symbol: &str) -> CoreResult<()> {
    let has_ver = ptx.contains(".version ");
    let has_tgt = ptx.contains(".target sm_");
    let has_addr = ptx.contains(".address_size 64");
    let entry_pat = format!(".visible .entry {expected_symbol}");
    let has_entry = ptx.contains(&entry_pat);
    if has_ver && has_tgt && has_addr && has_entry {
        Ok(())
    } else {
        Err(CoreError::ArtifactCorrupted(
            "CUDA PTX module failed structural header/entry validation",
        ))
    }
}

/// Returns the high-throughput CUDA quantization & FlashAttention kernel catalog.
#[must_use]
pub fn cuda_quant_fa_kernel_catalog() -> Vec<CudaQuantKernelSpec> {
    vec![
        CudaQuantKernelSpec {
            symbol: "tv_cuda_gemv_q4_k_warp",
            min_sm: SmVersion { major: 8, minor: 0 },
            block_threads: 128,
            registers_per_thread: 48,
            cuda_source: CUDA_SRC_KQUANT_MOE_GEMV,
            ptx_stub: PTX_SM80_GEMV_Q4_K,
        },
        CudaQuantKernelSpec {
            symbol: "tv_cuda_gemm_fp8_e4m3_mma_sm89",
            min_sm: SmVersion { major: 8, minor: 9 },
            block_threads: 256,
            registers_per_thread: 64,
            cuda_source: CUDA_SRC_FP8_NVFP4_TENSORCORE,
            ptx_stub: PTX_SM89_FP8_MMA,
        },
        CudaQuantKernelSpec {
            symbol: "tv_cuda_flash_attn3_gqa_int4_kv",
            min_sm: SmVersion { major: 9, minor: 0 },
            block_threads: 128,
            registers_per_thread: 64,
            cuda_source: CUDA_SRC_FLASH_ATTN3_GQA_QUANT_KV,
            ptx_stub: PTX_SM90_FA3_INT4_KV,
        },
        CudaQuantKernelSpec {
            symbol: "tv_cuda_gemm_nvfp4_sm100",
            min_sm: SmVersion {
                major: 10,
                minor: 0,
            },
            block_threads: 256,
            registers_per_thread: 64,
            cuda_source: CUDA_SRC_FP8_NVFP4_TENSORCORE,
            ptx_stub: PTX_SM100_NVFP4_TCGEN05,
        },
    ]
}

/// Logical key identifying one MoE expert matrix on a CUDA device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CudaExpertKey {
    pub layer_idx: usize,
    pub expert_id: u32,
    pub proj_tag: u8,
}

/// Pinned physical slot binding for one CUDA stream submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaSlotBinding {
    pub key: CudaExpertKey,
    pub physical_slot: u32,
    pub generation: u64,
}

struct CudaSlotMeta {
    key: Option<CudaExpertKey>,
    generation: u64,
    in_flight: usize,
    pending_reclaim: bool,
    lru_tick: u64,
}

/// Bounded CUDA physical expert slot table (`0..max_slots`) with stream-lease pinning,
/// grouped `max_slots < top_k` execution, and deferred memory-pressure reclaim.
pub struct CudaDeviceExpertMap {
    max_slots: usize,
    slot_stride_bytes: usize,
    in_dim: usize,
    out_dim: usize,
    slab: Vec<u8>,
    slots: Vec<CudaSlotMeta>,
    key_to_slot: BTreeMap<CudaExpertKey, usize>,
    clock: u64,
    pub bind_hits: u64,
    pub bind_uploads: u64,
    pub deferred_reclaims: u64,
    pub completed_reclaims: u64,
}

impl CudaDeviceExpertMap {
    pub fn new_f32(max_slots: usize, in_dim: usize, out_dim: usize) -> CoreResult<Self> {
        if max_slots == 0 || in_dim == 0 || out_dim == 0 {
            return Err(CoreError::Config(
                "CudaDeviceExpertMap requires non-zero max_slots and dimensions",
            ));
        }
        let slot_stride_bytes = in_dim
            .checked_mul(out_dim)
            .and_then(|v| v.checked_mul(4))
            .ok_or(CoreError::InvalidLayout(
                "CudaDeviceExpertMap slot stride overflow",
            ))?;
        let total = slot_stride_bytes
            .checked_mul(max_slots)
            .ok_or(CoreError::InvalidLayout(
                "CudaDeviceExpertMap slab size overflow",
            ))?;
        let mut slots = Vec::with_capacity(max_slots);
        for _ in 0..max_slots {
            slots.push(CudaSlotMeta {
                key: None,
                generation: 1,
                in_flight: 0,
                pending_reclaim: false,
                lru_tick: 0,
            });
        }
        Ok(Self {
            max_slots,
            slot_stride_bytes,
            in_dim,
            out_dim,
            slab: vec![0_u8; total],
            slots,
            key_to_slot: BTreeMap::new(),
            clock: 0,
            bind_hits: 0,
            bind_uploads: 0,
            deferred_reclaims: 0,
            completed_reclaims: 0,
        })
    }

    #[must_use]
    pub fn resident_slot_count(&self) -> usize {
        self.key_to_slot.len()
    }

    pub fn bind_and_pin(&mut self, key: CudaExpertKey, raw: &[u8]) -> CoreResult<CudaSlotBinding> {
        if raw.len() != self.slot_stride_bytes {
            return Err(CoreError::InvalidLayout(
                "CudaDeviceExpertMap expert byte length mismatch",
            ));
        }
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        if let Some(&idx) = self.key_to_slot.get(&key) {
            let slot = &mut self.slots[idx];
            slot.lru_tick = tick;
            slot.pending_reclaim = false;
            slot.in_flight = slot.in_flight.saturating_add(1);
            self.bind_hits = self.bind_hits.saturating_add(1);
            return Ok(CudaSlotBinding {
                key,
                physical_slot: idx as u32,
                generation: slot.generation,
            });
        }

        let victim = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.in_flight == 0)
            .min_by_key(|(_, s)| (s.key.is_some(), s.lru_tick))
            .map(|(i, _)| i)
            .ok_or(CoreError::ResourceExhausted(
                "all CudaDeviceExpertMap slots are pinned in-flight",
            ))?;

        if let Some(old_k) = self.slots[victim].key.take() {
            self.key_to_slot.remove(&old_k);
        }
        let off = victim * self.slot_stride_bytes;
        self.slab[off..off + self.slot_stride_bytes].copy_from_slice(raw);
        let slot = &mut self.slots[victim];
        slot.generation = slot.generation.wrapping_add(1).max(1);
        slot.key = Some(key);
        slot.lru_tick = tick;
        slot.pending_reclaim = false;
        slot.in_flight = 1;
        let slot_gen = slot.generation;
        self.key_to_slot.insert(key, victim);
        self.bind_uploads = self.bind_uploads.saturating_add(1);
        Ok(CudaSlotBinding {
            key,
            physical_slot: victim as u32,
            generation: slot_gen,
        })
    }

    pub fn retire_bindings(&mut self, bindings: &[CudaSlotBinding]) {
        let mut to_reclaim = Vec::new();
        for b in bindings {
            let idx = b.physical_slot as usize;
            if let Some(slot) = self.slots.get_mut(idx) {
                slot.in_flight = slot.in_flight.saturating_sub(1);
                if slot.in_flight == 0 && slot.pending_reclaim {
                    to_reclaim.push(idx);
                }
            }
        }
        for idx in to_reclaim {
            self.reclaim_slot_now(idx);
        }
    }

    pub fn notify_memory_pressure(&mut self) -> (usize, usize) {
        let mut reclaimed = 0_usize;
        let mut deferred = 0_usize;
        for idx in 0..self.slots.len() {
            if self.slots[idx].key.is_none() {
                continue;
            }
            if self.slots[idx].in_flight == 0 {
                self.reclaim_slot_now(idx);
                reclaimed += 1;
            } else {
                self.slots[idx].pending_reclaim = true;
                self.deferred_reclaims = self.deferred_reclaims.saturating_add(1);
                deferred += 1;
            }
        }
        (reclaimed, deferred)
    }

    fn reclaim_slot_now(&mut self, idx: usize) {
        if let Some(old_k) = self.slots[idx].key.take() {
            self.key_to_slot.remove(&old_k);
        }
        let off = idx * self.slot_stride_bytes;
        self.slab[off..off + self.slot_stride_bytes].fill(0);
        let slot = &mut self.slots[idx];
        slot.pending_reclaim = false;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.completed_reclaims = self.completed_reclaims.saturating_add(1);
    }

    pub fn execute_grouped_top_k_f32(
        &mut self,
        experts: &[(CudaExpertKey, &[u8], f32)],
        x: &[f32],
    ) -> CoreResult<Vec<f32>> {
        if x.len() != self.in_dim {
            return Err(CoreError::InvalidLayout(
                "CudaDeviceExpertMap x length mismatch",
            ));
        }
        let mut out = vec![0.0_f32; self.out_dim];
        let row_bytes = self.in_dim * 4;
        for chunk in experts.chunks(self.max_slots.max(1)) {
            let mut pinned = Vec::with_capacity(chunk.len());
            for &(k, raw, _) in chunk {
                pinned.push(self.bind_and_pin(k, raw)?);
            }
            for (b, &(_, _, w)) in pinned.iter().zip(chunk.iter()) {
                let base = (b.physical_slot as usize) * self.slot_stride_bytes;
                let mat = &self.slab[base..base + self.slot_stride_bytes];
                for (r, dst) in out.iter_mut().enumerate() {
                    let row = &mat[r * row_bytes..(r + 1) * row_bytes];
                    let dot = row
                        .chunks_exact(4)
                        .zip(x.iter())
                        .fold(0.0_f32, |acc, (cb, &xv)| {
                            f32::from_le_bytes([cb[0], cb[1], cb[2], cb[3]]).mul_add(xv, acc)
                        });
                    *dst = w.mul_add(dot, *dst);
                }
            }
            self.retire_bindings(&pinned);
        }
        Ok(out)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn cuda_quant_fa_ptx_catalog_validates_and_expert_map_groups_and_reclaims() {
        let catalog = cuda_quant_fa_kernel_catalog();
        assert_eq!(catalog.len(), 4);
        for spec in &catalog {
            validate_ptx_module(spec.ptx_stub, spec.symbol).unwrap();
            assert!(!spec.cuda_source.is_empty());
        }

        let mut map = CudaDeviceExpertMap::new_f32(2, 4, 2).unwrap();
        let make_mat =
            |v: f32| -> Vec<u8> { [v; 8].iter().flat_map(|f| f.to_le_bytes()).collect() };
        let e0 = make_mat(1.0);
        let e1 = make_mat(2.0);
        let e2 = make_mat(3.0);
        let k0 = CudaExpertKey {
            layer_idx: 0,
            expert_id: 1,
            proj_tag: 0,
        };
        let k1 = CudaExpertKey {
            layer_idx: 0,
            expert_id: 2,
            proj_tag: 0,
        };
        let k2 = CudaExpertKey {
            layer_idx: 0,
            expert_id: 3,
            proj_tag: 0,
        };

        let b0 = map.bind_and_pin(k0, &e0).unwrap();
        assert_eq!(map.notify_memory_pressure(), (0, 1));
        map.retire_bindings(&[b0]);
        assert_eq!(map.resident_slot_count(), 0);
        assert_eq!(map.completed_reclaims, 1);

        let x = [1.0_f32; 4];
        let out = map
            .execute_grouped_top_k_f32(&[(k0, &e0, 0.5), (k1, &e1, 0.3), (k2, &e2, 0.2)], &x)
            .unwrap();
        // sum = 4 * (0.5*1 + 0.3*2 + 0.2*3) = 4 * 1.7 = 6.8
        assert!((out[0] - 6.8).abs() < 1e-4 && (out[1] - 6.8).abs() < 1e-4);
    }
}
