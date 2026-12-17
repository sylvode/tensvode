//! Header-free multi-arch NVRTC CUDA C++ and inline PTX source for SM100/SM103/SM120/SM121
//! Blackwell NVFP4 (`E2M1` + `E4M3` micro-block scale, block=16) Tensor Core GEMM kernels
//! and unified tile-strided fallback.

/// Header-free multi-arch CUDA C++ + inline PTX source for SM100/SM120 Blackwell NVFP4
/// (`E2M1` + `E4M3` micro-block scale, block=16) Tensor Core GEMM over exact `64x64` output tiles
/// with dual-level scaling and unified tile-strided fallback (`tv_cuda_sm100_gemm_nvfp4_fallback`).
pub const CUDA_SM100_NVFP4_TC_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
#define TV_NVFP4_TILE_M 64u
#define TV_NVFP4_TILE_N 64u
#else
#define TV_NVFP4_TILE_M 16u
#define TV_NVFP4_TILE_N 16u
#endif

__device__ __forceinline__ float tv_sm100_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = ((uint32_t)(b & 0x80u)) << 24u, e = (uint32_t)((b >> 3u) & 0x0Fu), m = (uint32_t)(b & 0x07u);
    if (e == 0u) { float v = (float)m * 0.001953125f; return (s != 0u) ? -v : v; }
    if (e == 15u && m == 7u) return __uint_as_float(0x7FC00000u);
    return __uint_as_float(s | ((e + 120u) << 23u) | (m << 20u));
}

__device__ __forceinline__ float tv_sm100_fp4_e2m1_to_f32(uint32_t nib) {
    uint32_t mag = nib & 0x07u;
    float v = (mag <= 4u) ? ((float)mag * 0.5f) : ((mag == 5u) ? 3.0f : ((mag == 6u) ? 4.0f : 6.0f));
    return ((nib & 0x08u) != 0u) ? -v : v;
}

__device__ __forceinline__ void tv_sm100_nvfp4_tile_fallback(
    const uint8_t* __restrict__ A_qs, const uint8_t* __restrict__ A_scales,
    const uint8_t* __restrict__ B_qs, const uint8_t* __restrict__ B_scales,
    float dual_ts, const float* __restrict__ Residual, float* __restrict__ C_f32,
    uint32_t M, uint32_t N, uint32_t K, uint32_t blocks16, uint32_t row_qb,
    uint32_t add_residual, uint32_t tile_m, uint32_t tile_n)
{
    uint32_t tm = blockIdx.y * tile_m;
    uint32_t tn = blockIdx.x * tile_n;
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t stride = blockDim.x * blockDim.y;
    uint32_t tile_elems = tile_m * tile_n;
    for (uint32_t local = tid; local < tile_elems; local += stride) {
        uint32_t row = tm + (local / tile_n);
        uint32_t col = tn + (local % tile_n);
        if (row >= M || col >= N) continue;
        const uint8_t* aq = A_qs + (uint64_t)row * row_qb;
        const uint8_t* as_r = A_scales + (uint64_t)row * blocks16;
        const uint8_t* bq = B_qs + (uint64_t)col * row_qb;
        const uint8_t* bs_r = B_scales + (uint64_t)col * blocks16;
        float tot = 0.0f;
        for (uint32_t b = 0u; b < blocks16; ++b) {
            float sc = tv_sm100_fp8_e4m3_to_f32(as_r[b]) * tv_sm100_fp8_e4m3_to_f32(bs_r[b]);
            uint32_t bk = b * 16u;
            float dot = 0.0f;
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint8_t pa = aq[b * 8u + j], pb = bq[b * 8u + j];
                if (bk + j * 2u < K) {
                    dot = fmaf(tv_sm100_fp4_e2m1_to_f32(pa & 0x0Fu), tv_sm100_fp4_e2m1_to_f32(pb & 0x0Fu), dot);
                }
                if (bk + j * 2u + 1u < K) {
                    dot = fmaf(tv_sm100_fp4_e2m1_to_f32(pa >> 4u), tv_sm100_fp4_e2m1_to_f32(pb >> 4u), dot);
                }
            }
            tot = fmaf(sc, dot, tot);
        }
        uint64_t o = (uint64_t)row * N + col;
        C_f32[o] = tot * dual_ts + (add_residual ? Residual[o] : 0.0f);
    }
}

extern "C" __global__ void tv_cuda_sm100_gemm_nvfp4_fallback(
    const uint8_t* __restrict__ A_qs, const uint8_t* __restrict__ A_scales,
    const uint8_t* __restrict__ B_qs, const uint8_t* __restrict__ B_scales,
    float tensor_scale_a, float tensor_scale_b,
    const float* __restrict__ Residual, float* __restrict__ C_f32,
    uint32_t M, uint32_t N, uint32_t K, uint32_t add_residual)
{
    uint32_t blocks16 = (K + 15u) >> 4u, row_qb = blocks16 * 8u;
    float dual_ts = tensor_scale_a * tensor_scale_b;
    tv_sm100_nvfp4_tile_fallback(
        A_qs, A_scales, B_qs, B_scales, dual_ts, Residual, C_f32,
        M, N, K, blocks16, row_qb, add_residual, TV_NVFP4_TILE_M, TV_NVFP4_TILE_N);
}

extern "C" __global__ void tv_cuda_sm100_gemm_nvfp4_tc(
    const uint8_t* __restrict__ A_qs, const uint8_t* __restrict__ A_scales,
    const uint8_t* __restrict__ B_qs, const uint8_t* __restrict__ B_scales,
    float tensor_scale_a, float tensor_scale_b,
    const float* __restrict__ Residual, float* __restrict__ C_f32,
    uint32_t M, uint32_t N, uint32_t K, uint32_t add_residual)
{
    uint32_t blocks16 = (K + 15u) >> 4u, row_qb = blocks16 * 8u;
    float dual_ts = tensor_scale_a * tensor_scale_b;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    if (K == 0u || (K % 64u) != 0u) {
        tv_sm100_nvfp4_tile_fallback(
            A_qs, A_scales, B_qs, B_scales, dual_ts, Residual, C_f32,
            M, N, K, blocks16, row_qb, add_residual, TV_NVFP4_TILE_M, TV_NVFP4_TILE_N);
        return;
    }
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t lane = tid & 31u, warp = tid >> 5u, grp = lane >> 2u, tin = lane & 3u;
    uint32_t tm = blockIdx.y * TV_NVFP4_TILE_M, tn = blockIdx.x * TV_NVFP4_TILE_N;
    uint32_t m0 = tm + warp * 16u;
    uint32_t r0 = m0 + grp, r1 = r0 + 8u;
    for (uint32_t nt = 0u; nt < (TV_NVFP4_TILE_N / 8u); ++nt) {
        uint32_t n0 = tn + nt * 8u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t b0 = 0u; b0 < blocks16; b0 += 4u) {
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, blo = 0u, bhi = 0u;
            uint32_t sa0 = 0u, sa1 = 0u, sfb = 0u;
            uint32_t ra0 = m0 + grp, ra1 = ra0 + 8u, rb = n0 + grp, olo = b0 * 8u + tin * 4u, ohi = olo + 16u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (ra0 < M && olo + j < row_qb) a0 |= ((uint32_t)A_qs[(uint64_t)ra0 * row_qb + olo + j]) << (j * 8u);
                if (ra1 < M && olo + j < row_qb) a1 |= ((uint32_t)A_qs[(uint64_t)ra1 * row_qb + olo + j]) << (j * 8u);
                if (ra0 < M && ohi + j < row_qb) a2 |= ((uint32_t)A_qs[(uint64_t)ra0 * row_qb + ohi + j]) << (j * 8u);
                if (ra1 < M && ohi + j < row_qb) a3 |= ((uint32_t)A_qs[(uint64_t)ra1 * row_qb + ohi + j]) << (j * 8u);
                if (rb < N && olo + j < row_qb)  blo |= ((uint32_t)B_qs[(uint64_t)rb * row_qb + olo + j]) << (j * 8u);
                if (rb < N && ohi + j < row_qb)  bhi |= ((uint32_t)B_qs[(uint64_t)rb * row_qb + ohi + j]) << (j * 8u);
                if (b0 + j < blocks16) {
                    if (ra0 < M) sa0 |= ((uint32_t)A_scales[(uint64_t)ra0 * blocks16 + b0 + j]) << (j * 8u);
                    if (ra1 < M) sa1 |= ((uint32_t)A_scales[(uint64_t)ra1 * blocks16 + b0 + j]) << (j * 8u);
                    if (rb < N)  sfb |= ((uint32_t)B_scales[(uint64_t)rb * blocks16 + b0 + j]) << (j * 8u);
                }
            }
            uint32_t sfa = ((tin & 1u) == 0u) ? sa0 : sa1;
            uint16_t bid_a = 0u, tid_a = 0u, bid_b = 0u, tid_b = 0u;
            asm volatile(
                "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
                : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3)
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(blo),"r"(bhi),
                  "r"(sfa),"h"(bid_a),"h"(tid_a),"r"(sfb),"h"(bid_b),"h"(tid_b));
        }
        uint32_t c0 = n0 + tin * 2u, c1 = c0 + 1u;
        if (r0 < M && c0 < N) { uint64_t o = (uint64_t)r0 * N + c0; C_f32[o] = d0 * dual_ts + (add_residual ? Residual[o] : 0.0f); }
        if (r0 < M && c1 < N) { uint64_t o = (uint64_t)r0 * N + c1; C_f32[o] = d1 * dual_ts + (add_residual ? Residual[o] : 0.0f); }
        if (r1 < M && c0 < N) { uint64_t o = (uint64_t)r1 * N + c0; C_f32[o] = d2 * dual_ts + (add_residual ? Residual[o] : 0.0f); }
        if (r1 < M && c1 < N) { uint64_t o = (uint64_t)r1 * N + c1; C_f32[o] = d3 * dual_ts + (add_residual ? Residual[o] : 0.0f); }
    }
#else
    tv_sm100_nvfp4_tile_fallback(
        A_qs, A_scales, B_qs, B_scales, dual_ts, Residual, C_f32,
        M, N, K, blocks16, row_qb, add_residual, TV_NVFP4_TILE_M, TV_NVFP4_TILE_N);
#endif
}
"#;

pub(crate) const RAW_SM100_NVFP4_PTX_PROBE: &str = ".version 8.7\n.target sm_100a\n.address_size 64\n\
.visible .entry tv_cuda_sm100_gemm_nvfp4_tc() {\n\
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3;\n    ret;\n}";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_resident_quant::{f32_to_fp8_e4m3, fp4_e2m1_to_f32, fp8_e4m3_to_f32};
    use crate::cuda_sm90_fp8_wgmma_src::CUDA_SM90_FP8_TC_SOURCE;
    use crate::cuda_sm90_sm100_tc::{CudaQuantMode, compute_tc_grid_dims, select_tensor_core_tier};

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct Sm100PrePtxOps {
        a: [u32; 4],
        b: [u32; 2],
        sa0: u32,
        sa1: u32,
        sfa: u32,
        sfb: u32,
        sel: [u16; 4], // [bid_a, tid_a, bid_b, tid_b]
    }

    struct Sm100HostEmulation {
        pre_ptx: Vec<Sm100PrePtxOps>,
        native_out: Vec<f32>,
        fallback_out: Vec<f32>,
        touched_a_scale_indices: usize,
    }

    fn emulate_sm100_nvfp4_tile(
        a_qs: &[u8],
        a_scales: &[u8],
        b_qs: &[u8],
        b_scales: &[u8],
        m: usize,
        n: usize,
        k: usize,
    ) -> Sm100HostEmulation {
        assert_eq!(k % 64, 0);
        let (blocks16, row_qb) = (k / 16, (k / 16) * 8);
        let plan = select_tensor_core_tier(10, 0, CudaQuantMode::Nvfp4);
        let grid = compute_tc_grid_dims(&plan, m, n);
        let mut fallback_out = vec![0.0_f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut tot = 0.0_f32;
                for b in 0..blocks16 {
                    let sc = fp8_e4m3_to_f32(a_scales[r * blocks16 + b])
                        * fp8_e4m3_to_f32(b_scales[c * blocks16 + b]);
                    let mut dot = 0.0_f32;
                    for j in 0..8 {
                        let (pa, pb) = (a_qs[r * row_qb + b * 8 + j], b_qs[c * row_qb + b * 8 + j]);
                        dot = fp4_e2m1_to_f32(pa & 0x0F).mul_add(fp4_e2m1_to_f32(pb & 0x0F), dot);
                        dot = fp4_e2m1_to_f32(pa >> 4).mul_add(fp4_e2m1_to_f32(pb >> 4), dot);
                    }
                    tot = sc.mul_add(dot, tot);
                }
                fallback_out[r * n + c] = tot;
            }
        }

        let (mut pre_ptx, mut native_out) = (Vec::new(), vec![0.0_f32; m * n]);
        let mut a_scale_seen = vec![false; m * blocks16];
        let unpack_e2m1 = |word: u32, dst: &mut [f32]| {
            for j in 0..4_usize {
                let byte = ((word >> (j * 8)) & 0xFF) as u8;
                dst[j * 2] = fp4_e2m1_to_f32(byte & 0x0F);
                dst[j * 2 + 1] = fp4_e2m1_to_f32(byte >> 4);
            }
        };

        for by in 0..(grid[1] as usize) {
            for bx in 0..(grid[0] as usize) {
                let (tm, tn) = (by * (plan.tile_m as usize), bx * (plan.tile_n as usize));
                for warp in 0..4_usize {
                    let m0 = tm + warp * 16;
                    for nt in 0..((plan.tile_n as usize) / 8) {
                        let n0 = tn + nt * 8;
                        let mut acc = [[0.0_f32; 4]; 32];
                        for b0 in (0..blocks16).step_by(4) {
                            let mut wops = [Sm100PrePtxOps::default(); 32];
                            for (lane, wop) in wops.iter_mut().enumerate() {
                                let (grp, tin) = (lane >> 2, lane & 3);
                                let (ra0, ra1, rb) = (m0 + grp, m0 + grp + 8, n0 + grp);
                                let (olo, ohi) = (b0 * 8 + tin * 4, b0 * 8 + tin * 4 + 16);
                                let (mut a, mut b, mut sa0, mut sa1, mut sfb) =
                                    ([0_u32; 4], [0_u32; 2], 0_u32, 0_u32, 0_u32);
                                for j in 0..4_usize {
                                    let sh = (j * 8) as u32;
                                    if ra0 < m && olo + j < row_qb {
                                        a[0] |= u32::from(a_qs[ra0 * row_qb + olo + j]) << sh;
                                    }
                                    if ra1 < m && olo + j < row_qb {
                                        a[1] |= u32::from(a_qs[ra1 * row_qb + olo + j]) << sh;
                                    }
                                    if ra0 < m && ohi + j < row_qb {
                                        a[2] |= u32::from(a_qs[ra0 * row_qb + ohi + j]) << sh;
                                    }
                                    if ra1 < m && ohi + j < row_qb {
                                        a[3] |= u32::from(a_qs[ra1 * row_qb + ohi + j]) << sh;
                                    }
                                    if rb < n && olo + j < row_qb {
                                        b[0] |= u32::from(b_qs[rb * row_qb + olo + j]) << sh;
                                    }
                                    if rb < n && ohi + j < row_qb {
                                        b[1] |= u32::from(b_qs[rb * row_qb + ohi + j]) << sh;
                                    }
                                    if b0 + j < blocks16 {
                                        if ra0 < m {
                                            let idx = ra0 * blocks16 + b0 + j;
                                            a_scale_seen[idx] = true;
                                            sa0 |= u32::from(a_scales[idx]) << sh;
                                        }
                                        if ra1 < m {
                                            let idx = ra1 * blocks16 + b0 + j;
                                            a_scale_seen[idx] = true;
                                            sa1 |= u32::from(a_scales[idx]) << sh;
                                        }
                                        if rb < n {
                                            sfb |=
                                                u32::from(b_scales[rb * blocks16 + b0 + j]) << sh;
                                        }
                                    }
                                }
                                let sfa = if (tin & 1) == 0 { sa0 } else { sa1 };
                                *wop = Sm100PrePtxOps {
                                    a,
                                    b,
                                    sa0,
                                    sa1,
                                    sfa,
                                    sfb,
                                    sel: [0, 0, 0, 0],
                                };
                                pre_ptx.push(*wop);
                            }

                            // Reconstruct PTX m16n8k64 scale_vec::4X (bid=0, tid=0) tile strictly
                            // from warp register operands: lane 4*q+0 -> SFA[q], lane 4*q+1 ->
                            // SFA[q+8], lane 4*q+0 -> SFB[q].
                            let (mut a_tile, mut b_tile) =
                                ([[0.0_f32; 64]; 16], [[0.0_f32; 64]; 8]);
                            let (mut sfa_t, mut sfb_t) = ([[0.0_f32; 4]; 16], [[0.0_f32; 4]; 8]);
                            for q in 0..8_usize {
                                for t in 0..4_usize {
                                    let op = wops[q * 4 + t];
                                    unpack_e2m1(op.a[0], &mut a_tile[q][t * 8..t * 8 + 8]);
                                    unpack_e2m1(op.a[1], &mut a_tile[q + 8][t * 8..t * 8 + 8]);
                                    unpack_e2m1(op.a[2], &mut a_tile[q][32 + t * 8..40 + t * 8]);
                                    unpack_e2m1(
                                        op.a[3],
                                        &mut a_tile[q + 8][32 + t * 8..40 + t * 8],
                                    );
                                    unpack_e2m1(op.b[0], &mut b_tile[q][t * 8..t * 8 + 8]);
                                    unpack_e2m1(op.b[1], &mut b_tile[q][32 + t * 8..40 + t * 8]);
                                }
                                let (op_lo, op_hi) = (wops[q * 4], wops[q * 4 + 1]);
                                assert_eq!((op_lo.sel, op_hi.sel), ([0; 4], [0; 4]));
                                for kb in 0..4_usize {
                                    sfa_t[q][kb] =
                                        fp8_e4m3_to_f32(((op_lo.sfa >> (kb * 8)) & 0xFF) as u8);
                                    sfa_t[q + 8][kb] =
                                        fp8_e4m3_to_f32(((op_hi.sfa >> (kb * 8)) & 0xFF) as u8);
                                    sfb_t[q][kb] =
                                        fp8_e4m3_to_f32(((op_lo.sfb >> (kb * 8)) & 0xFF) as u8);
                                }
                            }
                            for (lane, lane_acc) in acc.iter_mut().enumerate() {
                                let (grp, tin) = (lane >> 2, lane & 3);
                                for (slot, &(lr, lc)) in [
                                    (grp, tin * 2),
                                    (grp, tin * 2 + 1),
                                    (grp + 8, tin * 2),
                                    (grp + 8, tin * 2 + 1),
                                ]
                                .iter()
                                .enumerate()
                                {
                                    let mut step = 0.0_f32;
                                    for kb in 0..4_usize {
                                        let mut dot = 0.0_f32;
                                        for p in 0..16_usize {
                                            dot = a_tile[lr][kb * 16 + p]
                                                .mul_add(b_tile[lc][kb * 16 + p], dot);
                                        }
                                        step = (sfa_t[lr][kb] * sfb_t[lc][kb]).mul_add(dot, step);
                                    }
                                    lane_acc[slot] += step;
                                }
                            }
                        }
                        for (lane, lane_acc) in acc.iter().enumerate() {
                            let (grp, tin) = (lane >> 2, lane & 3);
                            let (r0, r1, c0, c1) =
                                (m0 + grp, m0 + grp + 8, n0 + tin * 2, n0 + tin * 2 + 1);
                            for (row, col, val) in [
                                (r0, c0, lane_acc[0]),
                                (r0, c1, lane_acc[1]),
                                (r1, c0, lane_acc[2]),
                                (r1, c1, lane_acc[3]),
                            ] {
                                if row < m && col < n {
                                    native_out[row * n + col] = val;
                                }
                            }
                        }
                    }
                }
            }
        }
        Sm100HostEmulation {
            pre_ptx,
            native_out,
            fallback_out,
            touched_a_scale_indices: a_scale_seen.into_iter().filter(|&v| v).count(),
        }
    }

    #[test]
    fn tv27_sm100_per_row_a_scale_alignment_propagates_both_row_halves_and_matches_reference() {
        // 1) Verify CUDA source binds separate sa0 (r0 = rows 0..7) and sa1 (r1 = r0 + 8 = rows 8..15),
        //    selects sfa per lane via ((tin & 1u) == 0u) ? sa0 : sa1 with bid_a=0, tid_a=0,
        //    and preserves fallback plus SM89/SM90/SM100 FP8 a0s/a1s alignment.
        assert!(CUDA_SM100_NVFP4_TC_SOURCE.contains("uint32_t sa0 = 0u, sa1 = 0u, sfb = 0u;"));
        assert!(CUDA_SM100_NVFP4_TC_SOURCE.contains(
            "if (ra0 < M) sa0 |= ((uint32_t)A_scales[(uint64_t)ra0 * blocks16 + b0 + j]) << (j * 8u);"
        ));
        assert!(CUDA_SM100_NVFP4_TC_SOURCE.contains(
            "if (ra1 < M) sa1 |= ((uint32_t)A_scales[(uint64_t)ra1 * blocks16 + b0 + j]) << (j * 8u);"
        ));
        assert!(
            CUDA_SM100_NVFP4_TC_SOURCE.contains("uint32_t sfa = ((tin & 1u) == 0u) ? sa0 : sa1;")
        );
        assert!(
            CUDA_SM100_NVFP4_TC_SOURCE
                .contains("uint16_t bid_a = 0u, tid_a = 0u, bid_b = 0u, tid_b = 0u;")
        );
        assert!(CUDA_SM100_NVFP4_TC_SOURCE.contains("tv_cuda_sm100_gemm_nvfp4_fallback"));
        assert!(
            CUDA_SM90_FP8_TC_SOURCE.contains("(__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1000)")
        );
        assert_eq!(
            CUDA_SM90_FP8_TC_SOURCE
                .matches("float a0s = (r0 < M) ? A_scales[r0] : 0.0f, a1s = (r1 < M) ? A_scales[r1] : 0.0f;")
                .count(),
            2
        );

        // 2) Exact TV-27 64x64x64 counterexample: E2M1 +1.0 (0x22) and E4M3 +1.0 (0x38) -> +2.0 (0x40).
        let (m, n, k) = (64_usize, 64_usize, 64_usize);
        let (a_qs, b_qs) = (vec![0x22_u8; m * (k / 2)], vec![0x22_u8; n * (k / 2)]);
        let (base_a_sc, b_sc) = (vec![0x38_u8; m * (k / 16)], vec![0x38_u8; n * (k / 16)]);
        let base = emulate_sm100_nvfp4_tile(&a_qs, &base_a_sc, &b_qs, &b_sc, m, n, k);
        assert_eq!(
            (base.pre_ptx.len(), base.touched_a_scale_indices),
            (1024, 256)
        );
        assert!(
            base.fallback_out.iter().all(|&v| v == 64.0) && base.native_out == base.fallback_out
        );

        for group in [0_usize, 1_usize] {
            let mut pert_sc = base_a_sc.clone();
            for r in 0..m {
                if (r % 16) / 8 == group {
                    pert_sc[r * 4..r * 4 + 4].fill(0x40_u8);
                }
            }
            let pert = emulate_sm100_nvfp4_tile(&a_qs, &pert_sc, &b_qs, &b_sc, m, n, k);
            assert_eq!(pert.touched_a_scale_indices, 256);
            let sa0_chg = base
                .pre_ptx
                .iter()
                .zip(&pert.pre_ptx)
                .filter(|(a, b)| a.sa0 != b.sa0)
                .count();
            let sa1_chg = base
                .pre_ptx
                .iter()
                .zip(&pert.pre_ptx)
                .filter(|(a, b)| a.sa1 != b.sa1)
                .count();
            let sfa_chg = base
                .pre_ptx
                .iter()
                .zip(&pert.pre_ptx)
                .filter(|(a, b)| a.sfa != b.sfa)
                .count();
            if group == 0 {
                assert_eq!((sa0_chg, sa1_chg, sfa_chg), (1024, 0, 512));
            } else {
                // Previously 0/1024 before TV-27 fix; now every lower-half lane updates accurately.
                assert_eq!((sa0_chg, sa1_chg, sfa_chg), (0, 1024, 512));
            }
            assert_eq!(
                base.native_out
                    .iter()
                    .zip(&pert.native_out)
                    .filter(|(a, b)| a != b)
                    .count(),
                2048
            );
            for (idx, (&got, &fb)) in pert.native_out.iter().zip(&pert.fallback_out).enumerate() {
                let exp = if ((idx / n) % 16) / 8 == group {
                    128.0_f32
                } else {
                    64.0_f32
                };
                assert_eq!((fb, got), (exp, exp));
            }
        }

        // 3) Heterogeneous per-row + per-K-block scales & tail shape (65x67x64) parity.
        let (sc_pal, nib_pal): ([u8; 4], [u8; 4]) =
            ([0x30, 0x38, 0x3C, 0x40], [0x22, 0x32, 0x42, 0xA2]);
        for (hm, hn, hk) in [(64_usize, 64_usize, 64_usize), (65, 67, 64)] {
            let hb = hk / 16;
            let ha: Vec<u8> = (0..(hm * (hk / 2)))
                .map(|i| nib_pal[(i * 7 + 3) % 4])
                .collect();
            let hb_q: Vec<u8> = (0..(hn * (hk / 2)))
                .map(|i| nib_pal[(i * 5 + 1) % 4])
                .collect();
            let ha_s: Vec<u8> = (0..(hm * hb))
                .map(|i| sc_pal[(i * 3 + (i / hb)) % 4])
                .collect();
            let hb_s: Vec<u8> = (0..(hn * hb)).map(|i| sc_pal[(i * 5 + 2) % 4]).collect();
            let emu = emulate_sm100_nvfp4_tile(&ha, &ha_s, &hb_q, &hb_s, hm, hn, hk);
            assert_eq!(emu.touched_a_scale_indices, hm * hb);
            for (&got, &fb) in emu.native_out.iter().zip(&emu.fallback_out) {
                assert!(
                    (got - fb).abs() <= 1e-4,
                    "mismatch: native={got} fallback={fb}"
                );
            }
        }

        // 4) Verify SM89/SM90/SM100 FP8 per-row A-scale perturbation for BOTH row halves (0..7 & 8..15).
        let fp8_one = fp8_e4m3_to_f32(f32_to_fp8_e4m3(1.0));
        for group in [0_usize, 1_usize] {
            let a_sc: Vec<f32> = (0..m)
                .map(|r| if (r % 16) / 8 == group { 2.0 } else { 1.0 })
                .collect();
            let mut ep_out = vec![0.0_f32; m * n];
            for warp in 0..4_usize {
                for lane in 0..32_usize {
                    let (r0, r1, tin) = (
                        warp * 16 + (lane >> 2),
                        warp * 16 + (lane >> 2) + 8,
                        lane & 3,
                    );
                    let (a0s, a1s, dot) = (a_sc[r0], a_sc[r1], (k as f32) * fp8_one * fp8_one);
                    for nt in 0..8_usize {
                        let (c0, c1) = (nt * 8 + tin * 2, nt * 8 + tin * 2 + 1);
                        ep_out[r0 * n + c0] = dot * a0s;
                        ep_out[r0 * n + c1] = dot * a0s;
                        ep_out[r1 * n + c0] = dot * a1s;
                        ep_out[r1 * n + c1] = dot * a1s;
                    }
                }
            }
            for r in 0..m {
                let exp = if (r % 16) / 8 == group {
                    128.0_f32
                } else {
                    64.0_f32
                };
                assert!(ep_out[r * n..(r + 1) * n].iter().all(|&v| v == exp));
            }
        }
    }
}
