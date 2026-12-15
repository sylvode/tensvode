//! Zero-SDK NVRTC SM70..SM120 CUDA kernels for Mixed-Precision (FP16 / BF16) and
//! GPU-Native 4-Bit Double-Quantized NF4 QLoRA Training.
//!
//! All 6 kernels use 16x16 tiled `__shared__` memory with strict `__syncthreads()` barriers
//! after every tile read (zero WAR hazards under `compute-sanitizer --tool racecheck`),
//! FP32 accumulation, and zero external CUDA Toolkit headers.

pub const CUDA_TRAIN_QLORA_SM70_SOURCE: &str = r#"
__device__ __constant__ float TV_NF4_LUT[16] = {
    -1.0f,
    -0.6961928f,
    -0.52507305f,
    -0.3949175f,
    -0.28444138f,
    -0.18477343f,
    -0.09105004f,
    0.0f,
    0.0795803f,
    0.1609302f,
    0.2461123f,
    0.33791524f,
    0.44070983f,
    0.562617f,
    0.72295684f,
    1.0f
};

__device__ __forceinline__ float tv_f16_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int exp = (h >> 10) & 0x1Fu;
    unsigned int mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        float v = ldexpf((float)mant, -24);
        return (sign != 0u) ? -v : v;
    }
    if (exp == 31u) {
        return __uint_as_float(sign | 0x7F800000u | (mant << 13));
    }
    return __uint_as_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

__device__ __forceinline__ float tv_bf16_to_f32(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ float tv_nf4_dequant_at(
    const unsigned char* packed,
    const unsigned char* q_scales,
    float super_scale,
    unsigned int block_size,
    unsigned long long idx)
{
    unsigned char byte_val = packed[idx >> 1];
    unsigned int nib = ((idx & 1ull) == 0ull) ? (byte_val & 0x0Fu) : (byte_val >> 4);
    unsigned long long b_idx = idx / (unsigned long long)block_size;
    float absmax = (float)q_scales[b_idx] * super_scale;
    return TV_NF4_LUT[nib] * absmax;
}

extern "C" {

// 1. C[m,n] = (accumulate ? C : 0) + A_f32[m,k] @ B_f16[n,k]^T
__global__ void tv_cuda_matmul_nt_f16(
    const float* __restrict__ A,
    const unsigned short* __restrict__ B,
    float* __restrict__ C,
    int m, int k, int n, int accumulate)
{
    __shared__ float as[16][16];
    __shared__ float bs[16][16];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    int tiles = (k + 15) / 16;
    for (int t = 0; t < tiles; ++t) {
        int a_col = t * 16 + threadIdx.x;
        int b_col = t * 16 + threadIdx.y;
        as[threadIdx.y][threadIdx.x] = (row < m && a_col < k) ? A[row * k + a_col] : 0.0f;
        bs[threadIdx.y][threadIdx.x] = (col < n && b_col < k) ? tv_f16_to_f32(B[(unsigned long long)col * (unsigned long long)k + (unsigned long long)b_col]) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc = fmaf(as[threadIdx.y][i], bs[i][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        int idx = row * n + col;
        C[idx] = accumulate ? (C[idx] + acc) : acc;
    }
}

// 2. C[m,n] = (accumulate ? C : 0) + A_f32[m,k] @ B_f16[k,n]
__global__ void tv_cuda_matmul_nn_f16(
    const float* __restrict__ A,
    const unsigned short* __restrict__ B,
    float* __restrict__ C,
    int m, int k, int n, int accumulate)
{
    __shared__ float as[16][16];
    __shared__ float bs[16][16];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    int tiles = (k + 15) / 16;
    for (int t = 0; t < tiles; ++t) {
        int a_col = t * 16 + threadIdx.x;
        int b_row = t * 16 + threadIdx.y;
        as[threadIdx.y][threadIdx.x] = (row < m && a_col < k) ? A[row * k + a_col] : 0.0f;
        bs[threadIdx.y][threadIdx.x] = (b_row < k && col < n) ? tv_f16_to_f32(B[(unsigned long long)b_row * (unsigned long long)n + (unsigned long long)col]) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc = fmaf(as[threadIdx.y][i], bs[i][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        int idx = row * n + col;
        C[idx] = accumulate ? (C[idx] + acc) : acc;
    }
}

// 3. C[m,n] = (accumulate ? C : 0) + A_f32[m,k] @ B_bf16[n,k]^T
__global__ void tv_cuda_matmul_nt_bf16(
    const float* __restrict__ A,
    const unsigned short* __restrict__ B,
    float* __restrict__ C,
    int m, int k, int n, int accumulate)
{
    __shared__ float as[16][16];
    __shared__ float bs[16][16];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    int tiles = (k + 15) / 16;
    for (int t = 0; t < tiles; ++t) {
        int a_col = t * 16 + threadIdx.x;
        int b_col = t * 16 + threadIdx.y;
        as[threadIdx.y][threadIdx.x] = (row < m && a_col < k) ? A[row * k + a_col] : 0.0f;
        bs[threadIdx.y][threadIdx.x] = (col < n && b_col < k) ? tv_bf16_to_f32(B[(unsigned long long)col * (unsigned long long)k + (unsigned long long)b_col]) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc = fmaf(as[threadIdx.y][i], bs[i][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        int idx = row * n + col;
        C[idx] = accumulate ? (C[idx] + acc) : acc;
    }
}

// 4. C[m,n] = (accumulate ? C : 0) + A_f32[m,k] @ B_bf16[k,n]
__global__ void tv_cuda_matmul_nn_bf16(
    const float* __restrict__ A,
    const unsigned short* __restrict__ B,
    float* __restrict__ C,
    int m, int k, int n, int accumulate)
{
    __shared__ float as[16][16];
    __shared__ float bs[16][16];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    int tiles = (k + 15) / 16;
    for (int t = 0; t < tiles; ++t) {
        int a_col = t * 16 + threadIdx.x;
        int b_row = t * 16 + threadIdx.y;
        as[threadIdx.y][threadIdx.x] = (row < m && a_col < k) ? A[row * k + a_col] : 0.0f;
        bs[threadIdx.y][threadIdx.x] = (b_row < k && col < n) ? tv_bf16_to_f32(B[(unsigned long long)b_row * (unsigned long long)n + (unsigned long long)col]) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc = fmaf(as[threadIdx.y][i], bs[i][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        int idx = row * n + col;
        C[idx] = accumulate ? (C[idx] + acc) : acc;
    }
}

// 5. C[m,n] = (accumulate ? C : 0) + A_f32[m,k] @ dequant_nf4(B[n,k])^T
__global__ void tv_cuda_matmul_nt_nf4(
    const float* __restrict__ A,
    const unsigned char* __restrict__ packed,
    const unsigned char* __restrict__ q_scales,
    float super_scale,
    unsigned int block_size,
    float* __restrict__ C,
    int m, int k, int n, int accumulate)
{
    __shared__ float as[16][16];
    __shared__ float bs[16][16];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    int tiles = (k + 15) / 16;
    for (int t = 0; t < tiles; ++t) {
        int a_col = t * 16 + threadIdx.x;
        int b_col = t * 16 + threadIdx.y;
        as[threadIdx.y][threadIdx.x] = (row < m && a_col < k) ? A[row * k + a_col] : 0.0f;
        if (col < n && b_col < k) {
            unsigned long long w_idx = (unsigned long long)col * (unsigned long long)k + (unsigned long long)b_col;
            bs[threadIdx.y][threadIdx.x] = tv_nf4_dequant_at(packed, q_scales, super_scale, block_size, w_idx);
        } else {
            bs[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc = fmaf(as[threadIdx.y][i], bs[i][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        int idx = row * n + col;
        C[idx] = accumulate ? (C[idx] + acc) : acc;
    }
}

// 6. C[m,n] = (accumulate ? C : 0) + A_f32[m,k] @ dequant_nf4(B[k,n])
__global__ void tv_cuda_matmul_nn_nf4(
    const float* __restrict__ A,
    const unsigned char* __restrict__ packed,
    const unsigned char* __restrict__ q_scales,
    float super_scale,
    unsigned int block_size,
    float* __restrict__ C,
    int m, int k, int n, int accumulate)
{
    __shared__ float as[16][16];
    __shared__ float bs[16][16];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    int tiles = (k + 15) / 16;
    for (int t = 0; t < tiles; ++t) {
        int a_col = t * 16 + threadIdx.x;
        int b_row = t * 16 + threadIdx.y;
        as[threadIdx.y][threadIdx.x] = (row < m && a_col < k) ? A[row * k + a_col] : 0.0f;
        if (b_row < k && col < n) {
            unsigned long long w_idx = (unsigned long long)b_row * (unsigned long long)n + (unsigned long long)col;
            bs[threadIdx.y][threadIdx.x] = tv_nf4_dequant_at(packed, q_scales, super_scale, block_size, w_idx);
        } else {
            bs[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc = fmaf(as[threadIdx.y][i], bs[i][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        int idx = row * n + col;
        C[idx] = accumulate ? (C[idx] + acc) : acc;
    }
}

} // extern "C"
"#;
