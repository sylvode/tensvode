//! Header-free multi-arch NVRTC CUDA C++ and inline PTX source for SM90 Hopper FP8 E4M3FN
//! (`wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3`), SM89 Ada FP8 MMA, and pure-ALU
//! fallback Tensor Core GEMM kernels.

/// Header-free multi-arch CUDA C++ + inline PTX source for SM90 Hopper FP8 E4M3FN Tensor Core
/// GEMM (`wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3`), with SM89 Ada
/// (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` over exact `64x32` block tile),
/// unified tile-strided pure-ALU fallback (`tv_cuda_sm90_gemm_fp8_e4m3_fallback`), per-channel /
/// per-block scale epilogue, and residual add.
pub const CUDA_SM90_FP8_TC_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define TV_FP8_TILE_M 64u
#define TV_FP8_TILE_N 64u
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#define TV_FP8_TILE_M 64u
#define TV_FP8_TILE_N 32u
#else
#define TV_FP8_TILE_M 16u
#define TV_FP8_TILE_N 16u
#endif

__device__ __forceinline__ float tv_sm90_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = ((uint32_t)(b & 0x80u)) << 24u, e = (uint32_t)((b >> 3u) & 0x0Fu), m = (uint32_t)(b & 0x07u);
    if (e == 0u) { float v = (float)m * 0.001953125f; return (s != 0u) ? -v : v; }
    if (e == 15u && m == 7u) return __uint_as_float(0x7FC00000u);
    return __uint_as_float(s | ((e + 120u) << 23u) | (m << 20u));
}

__device__ __forceinline__ void tv_sm90_fp8_tile_fallback(
    const uint8_t* __restrict__ A_fp8, const uint8_t* __restrict__ B_fp8,
    const float* __restrict__ A_scales, const float* __restrict__ B_scales,
    const float* __restrict__ Residual, float* __restrict__ C_f32,
    uint32_t M, uint32_t N, uint32_t K, uint32_t block_k, uint32_t add_residual,
    uint32_t tile_m, uint32_t tile_n)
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
        const uint8_t* ar = A_fp8 + (uint64_t)row * K;
        const uint8_t* br = B_fp8 + (uint64_t)col * K;
        float tot = 0.0f;
        if (block_k) {
            uint32_t nkb = (K + block_k - 1u) / block_k;
            for (uint32_t kb = 0u; kb < nkb; ++kb) {
                uint32_t k0 = kb * block_k, k1 = (k0 + block_k < K) ? (k0 + block_k) : K;
                float acc = 0.0f;
                for (uint32_t k = k0; k < k1; ++k) {
                    acc = fmaf(tv_sm90_fp8_e4m3_to_f32(ar[k]), tv_sm90_fp8_e4m3_to_f32(br[k]), acc);
                }
                tot = fmaf(acc, B_scales[(uint64_t)col * nkb + kb], tot);
            }
        } else {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) {
                acc = fmaf(tv_sm90_fp8_e4m3_to_f32(ar[k]), tv_sm90_fp8_e4m3_to_f32(br[k]), acc);
            }
            tot = acc * B_scales[col];
        }
        uint64_t o = (uint64_t)row * N + col;
        C_f32[o] = tot * A_scales[row] + (add_residual ? Residual[o] : 0.0f);
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1000)
__device__ __forceinline__ uint64_t tv_wgmma_desc(const void* p, uint32_t sbo) {
    uint32_t a;
    asm("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }\n" : "=r"(a) : "l"(p));
    return (uint64_t)((a & 0x3FFFFu) >> 4u) | (1ULL << 16u) | (((uint64_t)((sbo & 0x3FFFFu) >> 4u)) << 32u);
}
#endif

extern "C" __global__ void tv_cuda_sm90_gemm_fp8_e4m3_fallback(
    const uint8_t* __restrict__ A_fp8, const uint8_t* __restrict__ B_fp8,
    const float* __restrict__ A_scales, const float* __restrict__ B_scales,
    const float* __restrict__ Residual, float* __restrict__ C_f32,
    uint32_t M, uint32_t N, uint32_t K, uint32_t block_k, uint32_t add_residual)
{
    tv_sm90_fp8_tile_fallback(
        A_fp8, B_fp8, A_scales, B_scales, Residual, C_f32,
        M, N, K, block_k, add_residual, TV_FP8_TILE_M, TV_FP8_TILE_N);
}

extern "C" __global__ void tv_cuda_sm90_gemm_fp8_e4m3_tc(
    const uint8_t* __restrict__ A_fp8, const uint8_t* __restrict__ B_fp8,
    const float* __restrict__ A_scales, const float* __restrict__ B_scales,
    const float* __restrict__ Residual, float* __restrict__ C_f32,
    uint32_t M, uint32_t N, uint32_t K, uint32_t block_k, uint32_t add_residual)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1000)
    if (K == 0u || (K % 32u) != 0u || (block_k != 0u && (block_k % 32u) != 0u)) {
        tv_sm90_fp8_tile_fallback(
            A_fp8, B_fp8, A_scales, B_scales, Residual, C_f32,
            M, N, K, block_k, add_residual, TV_FP8_TILE_M, TV_FP8_TILE_N);
        return;
    }
    __shared__ __align__(128) uint8_t sa[2048u];
    __shared__ __align__(128) uint8_t sb[2048u];
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t warp = tid >> 5u, lane = tid & 31u;
    uint32_t tm = blockIdx.y * TV_FP8_TILE_M, tn = blockIdx.x * TV_FP8_TILE_N;
    uint32_t nkb = block_k ? ((K + block_k - 1u) / block_k) : 1u, kstep = block_k ? block_k : K;
    float tot[32], d[32];
    #pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) { tot[i] = 0.0f; d[i] = 0.0f; }
    uint64_t da = tv_wgmma_desc(sa, 256u), db = tv_wgmma_desc(sb, 256u);
    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        uint32_t ks = kb * kstep, ke = (ks + kstep < K) ? (ks + kstep) : K;
        #pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) d[i] = 0.0f;
        for (uint32_t k0 = ks; k0 < ke; k0 += 32u) {
            for (uint32_t idx = tid; idx < 2048u; idx += 128u) {
                uint32_t r = idx >> 5u, gk = k0 + (idx & 31u);
                sa[idx] = (tm + r < M && gk < ke) ? A_fp8[(uint64_t)(tm + r) * K + gk] : 0u;
                sb[idx] = (tn + r < N && gk < ke) ? B_fp8[(uint64_t)(tn + r) * K + gk] : 0u;
            }
            __syncthreads();
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile(
                "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
                "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1;\n"
                : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
                  "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
                  "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
                  "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
                : "l"(da), "l"(db));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            __syncthreads();
        }
        uint32_t cp = (lane & 3u) * 2u;
        #pragma unroll
        for (uint32_t ng = 0u; ng < 8u; ++ng) {
            uint32_t c0 = tn + ng * 8u + cp, c1 = c0 + 1u;
            float s0 = (c0 < N) ? B_scales[block_k ? ((uint64_t)c0 * nkb + kb) : c0] : 0.0f;
            float s1 = (c1 < N) ? B_scales[block_k ? ((uint64_t)c1 * nkb + kb) : c1] : 0.0f;
            tot[ng*4u+0u] = fmaf(d[ng*4u+0u], s0, tot[ng*4u+0u]); tot[ng*4u+1u] = fmaf(d[ng*4u+1u], s1, tot[ng*4u+1u]);
            tot[ng*4u+2u] = fmaf(d[ng*4u+2u], s0, tot[ng*4u+2u]); tot[ng*4u+3u] = fmaf(d[ng*4u+3u], s1, tot[ng*4u+3u]);
        }
    }
    uint32_t r0 = tm + warp * 16u + (lane >> 2u), r1 = r0 + 8u, cp = (lane & 3u) * 2u;
    float a0s = (r0 < M) ? A_scales[r0] : 0.0f, a1s = (r1 < M) ? A_scales[r1] : 0.0f;
    #pragma unroll
    for (uint32_t ng = 0u; ng < 8u; ++ng) {
        uint32_t c0 = tn + ng * 8u + cp, c1 = c0 + 1u;
        if (r0 < M && c0 < N) { uint64_t o = (uint64_t)r0 * N + c0; C_f32[o] = tot[ng*4u+0u]*a0s + (add_residual ? Residual[o] : 0.0f); }
        if (r0 < M && c1 < N) { uint64_t o = (uint64_t)r0 * N + c1; C_f32[o] = tot[ng*4u+1u]*a0s + (add_residual ? Residual[o] : 0.0f); }
        if (r1 < M && c0 < N) { uint64_t o = (uint64_t)r1 * N + c0; C_f32[o] = tot[ng*4u+2u]*a1s + (add_residual ? Residual[o] : 0.0f); }
        if (r1 < M && c1 < N) { uint64_t o = (uint64_t)r1 * N + c1; C_f32[o] = tot[ng*4u+3u]*a1s + (add_residual ? Residual[o] : 0.0f); }
    }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    if (K == 0u || (K % 32u) != 0u || (block_k != 0u && (block_k % 32u) != 0u)) {
        tv_sm90_fp8_tile_fallback(
            A_fp8, B_fp8, A_scales, B_scales, Residual, C_f32,
            M, N, K, block_k, add_residual, TV_FP8_TILE_M, TV_FP8_TILE_N);
        return;
    }
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t lane = tid & 31u, warp = tid >> 5u, grp = lane >> 2u, tin = lane & 3u;
    uint32_t tm = blockIdx.y * TV_FP8_TILE_M, tn = blockIdx.x * TV_FP8_TILE_N;
    uint32_t m0 = tm + warp * 16u;
    uint32_t nkb = block_k ? ((K + block_k - 1u) / block_k) : 1u, kstep = block_k ? block_k : K;
    uint32_t r0 = m0 + grp, r1 = r0 + 8u;
    float a0s = (r0 < M) ? A_scales[r0] : 0.0f, a1s = (r1 < M) ? A_scales[r1] : 0.0f;
    for (uint32_t nt = 0u; nt < (TV_FP8_TILE_N / 8u); ++nt) {
        uint32_t n0 = tn + nt * 8u;
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (uint32_t kb = 0u; kb < nkb; ++kb) {
            uint32_t ks = kb * kstep, ke = (ks + kstep < K) ? (ks + kstep) : K;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint32_t k0 = ks; k0 < ke; k0 += 32u) {
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, b0 = 0u, b1 = 0u;
                uint32_t ra0 = m0 + grp, ra1 = ra0 + 8u, rb = n0 + grp;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t kl = k0 + tin * 4u + j, kh = kl + 16u;
                    if (ra0 < M && kl < ke) a0 |= ((uint32_t)A_fp8[(uint64_t)ra0 * K + kl]) << (j * 8u);
                    if (ra1 < M && kl < ke) a1 |= ((uint32_t)A_fp8[(uint64_t)ra1 * K + kl]) << (j * 8u);
                    if (ra0 < M && kh < ke) a2 |= ((uint32_t)A_fp8[(uint64_t)ra0 * K + kh]) << (j * 8u);
                    if (ra1 < M && kh < ke) a3 |= ((uint32_t)A_fp8[(uint64_t)ra1 * K + kh]) << (j * 8u);
                    if (rb < N && kl < ke)  b0 |= ((uint32_t)B_fp8[(uint64_t)rb * K + kl]) << (j * 8u);
                    if (rb < N && kh < ke)  b1 |= ((uint32_t)B_fp8[(uint64_t)rb * K + kh]) << (j * 8u);
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            }
            uint32_t c0 = n0 + tin * 2u, c1 = c0 + 1u;
            float s0 = (c0 < N) ? B_scales[block_k ? ((uint64_t)c0 * nkb + kb) : c0] : 0.0f;
            float s1 = (c1 < N) ? B_scales[block_k ? ((uint64_t)c1 * nkb + kb) : c1] : 0.0f;
            t0 = fmaf(d0, s0, t0); t1 = fmaf(d1, s1, t1); t2 = fmaf(d2, s0, t2); t3 = fmaf(d3, s1, t3);
        }
        uint32_t c0 = n0 + tin * 2u, c1 = c0 + 1u;
        if (r0 < M && c0 < N) { uint64_t o = (uint64_t)r0 * N + c0; C_f32[o] = t0 * a0s + (add_residual ? Residual[o] : 0.0f); }
        if (r0 < M && c1 < N) { uint64_t o = (uint64_t)r0 * N + c1; C_f32[o] = t1 * a0s + (add_residual ? Residual[o] : 0.0f); }
        if (r1 < M && c0 < N) { uint64_t o = (uint64_t)r1 * N + c0; C_f32[o] = t2 * a1s + (add_residual ? Residual[o] : 0.0f); }
        if (r1 < M && c1 < N) { uint64_t o = (uint64_t)r1 * N + c1; C_f32[o] = t3 * a1s + (add_residual ? Residual[o] : 0.0f); }
    }
#else
    tv_sm90_fp8_tile_fallback(
        A_fp8, B_fp8, A_scales, B_scales, Residual, C_f32,
        M, N, K, block_k, add_residual, TV_FP8_TILE_M, TV_FP8_TILE_N);
#endif
}
"#;

pub(crate) const RAW_SM90_FP8_PTX_PROBE: &str = ".version 8.3\n.target sm_90a\n.address_size 64\n\
.visible .entry tv_cuda_sm90_gemm_fp8_e4m3_tc() {\n\
    wgmma.fence.sync.aligned;\n    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3;\n    ret;\n}";
