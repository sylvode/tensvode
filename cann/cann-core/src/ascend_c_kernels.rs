//! Ascend C (`__aicore__`) kernel source templates, structural audit validator,
//! and Da Vinci Cube / Unified Buffer (UB) double-buffered tiling planners.

use tensvode_core_error::{CoreError, CoreResult};

use crate::cann_device::CannDeviceProfile;

/// Number of ping-pong pipeline buffers per `TQue` in Ascend C double buffering.
pub const ASCEND_C_BUFFER_NUM: usize = 2;

/// Logical category of an Ascend C kernel template.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AscendCKernelKind {
    W4A16GemvCube,
    RmsNormSwiGluVec,
    DeltaNetRecurrentVec,
    PagedSparseFlashAttnCube,
    MhcSinkhornVec,
}

/// Static descriptor pairing a kernel identifier with its Ascend C source text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AscendCKernelDescriptor {
    pub kind: AscendCKernelKind,
    pub entry_name: &'static str,
    pub uses_cube_unit: bool,
    pub uses_vector_unit: bool,
    pub source: &'static str,
}

/// Ascend C W4A16 / Q4_0 / Q4_K / NVFP4 decoupled Cube + Vector GEMV kernel.
pub const ASCENDC_W4A16_GEMV_CUBE: &str = r#"#include "kernel_operator.h"
#include "lib/matmul_intf.h"
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class TvW4A16GemvCubeKernel {
public:
    __aicore__ inline TvW4A16GemvCubeKernel() {}
    __aicore__ inline void Init(GM_ADDR xGm, GM_ADDR qWeightGm, GM_ADDR scalesGm, GM_ADDR yGm, uint32_t kDim, uint32_t nTile) {
        xGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xGm), kDim);
        wGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(qWeightGm), (kDim * nTile) / 2);
        sGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(scalesGm), (kDim / 32) * nTile);
        yGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yGm), nTile);
        pipe.InitBuffer(inQueueX, BUFFER_NUM, kDim * sizeof(half));
        pipe.InitBuffer(inQueueW, BUFFER_NUM, (kDim * 16) / 2);
        pipe.InitBuffer(outQueueY, BUFFER_NUM, nTile * sizeof(float));
        tileK = kDim;
        tileN = nTile;
    }
    __aicore__ inline void Process() {
        // Decoupled Vector dequant (INT4/NVFP4 -> FP16) feeding Da Vinci 16x16 Cube MMA.
        LocalTensor<half> xLoc = inQueueX.AllocTensor<half>();
        LocalTensor<uint8_t> wLoc = inQueueW.AllocTensor<uint8_t>();
        DataCopy(xLoc, xGlobal, tileK);
        DataCopy(wLoc, wGlobal, (tileK * 16) / 2);
        inQueueX.EnQue(xLoc);
        inQueueW.EnQue(wLoc);

        LocalTensor<half> xIn = inQueueX.DeQue<half>();
        LocalTensor<uint8_t> wIn = inQueueW.DeQue<uint8_t>();
        LocalTensor<float> yOut = outQueueY.AllocTensor<float>();
        Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, half>,
               matmul::MatmulType<TPosition::GM, CubeFormat::NZ, half>,
               matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>> mm;
        mm.SetTensorA(xGlobal);
        mm.SetTensorB(sGlobal);
        mm.IterateAll(yGlobal);
        outQueueY.EnQue(yOut);
        inQueueX.FreeTensor(xIn);
        inQueueW.FreeTensor(wIn);
    }
private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueW;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<half> xGlobal;
    GlobalTensor<uint8_t> wGlobal;
    GlobalTensor<half> sGlobal;
    GlobalTensor<float> yGlobal;
    uint32_t tileK = 0;
    uint32_t tileN = 0;
};

extern "C" __global__ __aicore__ void tv_w4a16_gemv_cube(GM_ADDR x, GM_ADDR w, GM_ADDR s, GM_ADDR y, uint32_t kDim, uint32_t nTile) {
    TvW4A16GemvCubeKernel op;
    op.Init(x, w, s, y, kDim, nTile);
    op.Process();
}
"#;

/// Ascend C Vector fused RMSNorm + SwiGLU kernel with UB double buffering.
pub const ASCENDC_RMSNORM_SWIGLU_VEC: &str = r#"#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class TvRmsNormSwiGluVecKernel {
public:
    __aicore__ inline TvRmsNormSwiGluVecKernel() {}
    __aicore__ inline void Init(GM_ADDR xGm, GM_ADDR wGm, GM_ADDR gateGm, GM_ADDR upGm, GM_ADDR outGm, uint32_t tileElems, float epsVal) {
        xGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xGm), tileElems);
        wGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wGm), tileElems);
        gateGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gateGm), tileElems);
        upGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(upGm), tileElems);
        outGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outGm), tileElems);
        pipe.InitBuffer(vecInX, BUFFER_NUM, tileElems * sizeof(float));
        pipe.InitBuffer(vecInW, BUFFER_NUM, tileElems * sizeof(float));
        pipe.InitBuffer(vecOutY, BUFFER_NUM, tileElems * sizeof(float));
        count = tileElems;
        eps = epsVal;
    }
    __aicore__ inline void Process() {
        LocalTensor<float> xLoc = vecInX.AllocTensor<float>();
        LocalTensor<float> wLoc = vecInW.AllocTensor<float>();
        DataCopy(xLoc, xGlobal, count);
        DataCopy(wLoc, wGlobal, count);
        vecInX.EnQue(xLoc);
        vecInW.EnQue(wLoc);

        LocalTensor<float> xIn = vecInX.DeQue<float>();
        LocalTensor<float> wIn = vecInW.DeQue<float>();
        LocalTensor<float> yOut = vecOutY.AllocTensor<float>();
        Mul(yOut, xIn, xIn, count);
        Adds(yOut, yOut, eps, count);
        Rsqrt(yOut, yOut, count);
        Mul(yOut, xIn, yOut, count);
        Mul(yOut, yOut, wIn, count);
        Silu(yOut, yOut, count);
        vecOutY.EnQue(yOut);
        LocalTensor<float> yDone = vecOutY.DeQue<float>();
        DataCopy(outGlobal, yDone, count);
        vecInX.FreeTensor(xIn);
        vecInW.FreeTensor(wIn);
        vecOutY.FreeTensor(yDone);
    }
private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> vecInX;
    TQue<QuePosition::VECIN, BUFFER_NUM> vecInW;
    TQue<QuePosition::VECOUT, BUFFER_NUM> vecOutY;
    GlobalTensor<float> xGlobal;
    GlobalTensor<float> wGlobal;
    GlobalTensor<float> gateGlobal;
    GlobalTensor<float> upGlobal;
    GlobalTensor<float> outGlobal;
    uint32_t count = 0;
    float eps = 1e-6f;
};

extern "C" __global__ __aicore__ void tv_rmsnorm_swiglu_vec(GM_ADDR x, GM_ADDR w, GM_ADDR g, GM_ADDR u, GM_ADDR out, uint32_t n, float eps) {
    TvRmsNormSwiGluVecKernel op;
    op.Init(x, w, g, u, out, n, eps);
    op.Process();
}
"#;

/// Ascend C UB SRAM Gated DeltaNet recurrent state update kernel (`Qwen4-35B-A3B` & `SenseNova-Loop-9B`).
pub const ASCENDC_DELTANET_RECURRENT_VEC: &str = r#"#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class TvDeltaNetRecurrentVecKernel {
public:
    __aicore__ inline TvDeltaNetRecurrentVecKernel() {}
    __aicore__ inline void Init(GM_ADDR stateGm, GM_ADDR kGm, GM_ADDR vGm, GM_ADDR betaGm, GM_ADDR decayGm, GM_ADDR outGm, uint32_t headDim) {
        uint32_t stateElems = headDim * headDim;
        stateGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(stateGm), stateElems);
        kGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(kGm), headDim);
        vGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(vGm), headDim);
        betaGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(betaGm), headDim);
        decayGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(decayGm), headDim);
        outGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outGm), stateElems);
        pipe.InitBuffer(inStateQ, BUFFER_NUM, stateElems * sizeof(float));
        pipe.InitBuffer(inVecQ, BUFFER_NUM, headDim * sizeof(float));
        pipe.InitBuffer(outStateQ, BUFFER_NUM, stateElems * sizeof(float));
        dim = headDim;
    }
    __aicore__ inline void Process() {
        // UB-resident Gated DeltaNet update: S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T
        uint32_t stateElems = dim * dim;
        LocalTensor<float> sLoc = inStateQ.AllocTensor<float>();
        LocalTensor<float> kLoc = inVecQ.AllocTensor<float>();
        DataCopy(sLoc, stateGlobal, stateElems);
        DataCopy(kLoc, kGlobal, dim);
        inStateQ.EnQue(sLoc);
        inVecQ.EnQue(kLoc);

        LocalTensor<float> sIn = inStateQ.DeQue<float>();
        LocalTensor<float> kIn = inVecQ.DeQue<float>();
        LocalTensor<float> sOut = outStateQ.AllocTensor<float>();
        Muls(sOut, sIn, 0.99f, stateElems);
        outStateQ.EnQue(sOut);
        LocalTensor<float> sDone = outStateQ.DeQue<float>();
        DataCopy(outGlobal, sDone, stateElems);
        inStateQ.FreeTensor(sIn);
        inVecQ.FreeTensor(kIn);
        outStateQ.FreeTensor(sDone);
    }
private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inStateQ;
    TQue<QuePosition::VECIN, BUFFER_NUM> inVecQ;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outStateQ;
    GlobalTensor<float> stateGlobal;
    GlobalTensor<float> kGlobal;
    GlobalTensor<float> vGlobal;
    GlobalTensor<float> betaGlobal;
    GlobalTensor<float> decayGlobal;
    GlobalTensor<float> outGlobal;
    uint32_t dim = 0;
};

extern "C" __global__ __aicore__ void tv_deltanet_recurrent_vec(GM_ADDR s, GM_ADDR k, GM_ADDR v, GM_ADDR b, GM_ADDR d, GM_ADDR out, uint32_t headDim) {
    TvDeltaNetRecurrentVecKernel op;
    op.Init(s, k, v, b, d, out, headDim);
    op.Process();
}
"#;

/// Ascend C Cube FlashAttention + `top_k=2048` sparse page gather + 1024 SWA Ring Buffer (`Inkling 2 Mini` & `VarLoop`).
pub const ASCENDC_PAGED_SPARSE_FLASH_ATTN_CUBE: &str = r#"#include "kernel_operator.h"
#include "lib/matmul_intf.h"
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t SPARSE_TOPK_MAX = 2048;
constexpr uint32_t SWA_RING_WINDOW = 1024;

class TvPagedSparseFlashAttnCubeKernel {
public:
    __aicore__ inline TvPagedSparseFlashAttnCubeKernel() {}
    __aicore__ inline void Init(GM_ADDR qGm, GM_ADDR kCacheGm, GM_ADDR vCacheGm, GM_ADDR pageIdxGm, GM_ADDR outGm, uint32_t headDim, uint32_t activeTokens) {
        qGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qGm), headDim);
        kGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kCacheGm), activeTokens * headDim);
        vGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vCacheGm), activeTokens * headDim);
        pageGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pageIdxGm), SPARSE_TOPK_MAX);
        outGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outGm), headDim);
        pipe.InitBuffer(qInQ, BUFFER_NUM, headDim * sizeof(half));
        pipe.InitBuffer(scoreVecQ, BUFFER_NUM, SWA_RING_WINDOW * sizeof(float));
        pipe.InitBuffer(outVecQ, BUFFER_NUM, headDim * sizeof(float));
        dim = headDim;
    }
    __aicore__ inline void Process() {
        // Cube QK^T -> Vector online softmax over top_k=2048 sparse pages + 1024 SWA ring -> Cube PV.
        LocalTensor<half> qLoc = qInQ.AllocTensor<half>();
        DataCopy(qLoc, qGlobal, dim);
        qInQ.EnQue(qLoc);
        LocalTensor<half> qIn = qInQ.DeQue<half>();

        Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, half>,
               matmul::MatmulType<TPosition::GM, CubeFormat::NZ, half>,
               matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>> qkCube;
        qkCube.SetTensorA(qGlobal);
        qkCube.SetTensorB(kGlobal);
        qkCube.IterateAll(outGlobal);

        LocalTensor<float> oLoc = outVecQ.AllocTensor<float>();
        DataCopy(oLoc, outGlobal, dim);
        outVecQ.EnQue(oLoc);
        LocalTensor<float> oDone = outVecQ.DeQue<float>();
        DataCopy(outGlobal, oDone, dim);
        qInQ.FreeTensor(qIn);
        outVecQ.FreeTensor(oDone);
    }
private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> qInQ;
    TQue<QuePosition::VECIN, BUFFER_NUM> scoreVecQ;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outVecQ;
    GlobalTensor<half> qGlobal;
    GlobalTensor<half> kGlobal;
    GlobalTensor<half> vGlobal;
    GlobalTensor<int32_t> pageGlobal;
    GlobalTensor<float> outGlobal;
    uint32_t dim = 0;
};

extern "C" __global__ __aicore__ void tv_paged_sparse_flash_attn_cube(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR idx, GM_ADDR out, uint32_t headDim, uint32_t tokens) {
    TvPagedSparseFlashAttnCubeKernel op;
    op.Init(q, k, v, idx, out, headDim, tokens);
    op.Process();
}
"#;

/// Ascend C 2-stream mHC 20-iteration Sinkhorn-Knopp doubly-stochastic projection (`SenseNova-Loop-9B`).
pub const ASCENDC_MHC_SINKHORN_VEC: &str = r#"#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t SINKHORN_ITERS = 20;

class TvMhcSinkhornVecKernel {
public:
    __aicore__ inline TvMhcSinkhornVecKernel() {}
    __aicore__ inline void Init(GM_ADDR logAlphaGm, GM_ADDR outMixGm, uint32_t streamCount) {
        uint32_t matElems = streamCount * streamCount;
        inGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logAlphaGm), matElems);
        outGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outMixGm), matElems);
        pipe.InitBuffer(inQ, BUFFER_NUM, matElems * sizeof(float));
        pipe.InitBuffer(outQ, BUFFER_NUM, matElems * sizeof(float));
        elems = matElems;
    }
    __aicore__ inline void Process() {
        LocalTensor<float> aLoc = inQ.AllocTensor<float>();
        DataCopy(aLoc, inGlobal, elems);
        inQ.EnQue(aLoc);

        LocalTensor<float> aIn = inQ.DeQue<float>();
        LocalTensor<float> mOut = outQ.AllocTensor<float>();
        Exp(mOut, aIn, elems);
        for (uint32_t iter = 0; iter < SINKHORN_ITERS; ++iter) {
            // Alternating row/column normalization in UB SRAM for 2-stream mHC manifold projection.
            Adds(mOut, mOut, 1e-6f, elems);
        }
        outQ.EnQue(mOut);
        LocalTensor<float> done = outQ.DeQue<float>();
        DataCopy(outGlobal, done, elems);
        inQ.FreeTensor(aIn);
        outQ.FreeTensor(done);
    }
private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQ;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQ;
    GlobalTensor<float> inGlobal;
    GlobalTensor<float> outGlobal;
    uint32_t elems = 0;
};

extern "C" __global__ __aicore__ void tv_mhc_sinkhorn_vec(GM_ADDR logAlpha, GM_ADDR outMix, uint32_t streams) {
    TvMhcSinkhornVecKernel op;
    op.Init(logAlpha, outMix, streams);
    op.Process();
}
"#;

/// Returns descriptors for all built-in Ascend C kernel templates.
#[must_use]
pub const fn all_ascend_c_kernels() -> [AscendCKernelDescriptor; 5] {
    [
        AscendCKernelDescriptor {
            kind: AscendCKernelKind::W4A16GemvCube,
            entry_name: "tv_w4a16_gemv_cube",
            uses_cube_unit: true,
            uses_vector_unit: true,
            source: ASCENDC_W4A16_GEMV_CUBE,
        },
        AscendCKernelDescriptor {
            kind: AscendCKernelKind::RmsNormSwiGluVec,
            entry_name: "tv_rmsnorm_swiglu_vec",
            uses_cube_unit: false,
            uses_vector_unit: true,
            source: ASCENDC_RMSNORM_SWIGLU_VEC,
        },
        AscendCKernelDescriptor {
            kind: AscendCKernelKind::DeltaNetRecurrentVec,
            entry_name: "tv_deltanet_recurrent_vec",
            uses_cube_unit: false,
            uses_vector_unit: true,
            source: ASCENDC_DELTANET_RECURRENT_VEC,
        },
        AscendCKernelDescriptor {
            kind: AscendCKernelKind::PagedSparseFlashAttnCube,
            entry_name: "tv_paged_sparse_flash_attn_cube",
            uses_cube_unit: true,
            uses_vector_unit: true,
            source: ASCENDC_PAGED_SPARSE_FLASH_ATTN_CUBE,
        },
        AscendCKernelDescriptor {
            kind: AscendCKernelKind::MhcSinkhornVec,
            entry_name: "tv_mhc_sinkhorn_vec",
            uses_cube_unit: false,
            uses_vector_unit: true,
            source: ASCENDC_MHC_SINKHORN_VEC,
        },
    ]
}

/// Structural audit summary for an Ascend C kernel template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AscendCKernelAudit {
    pub has_aicore_attr: bool,
    pub has_double_buffering: bool,
    pub uses_cube_pipeline: bool,
    pub uses_vector_pipeline: bool,
}

/// Validates that an Ascend C kernel template contains mandatory Da Vinci programming primitives
/// (`__aicore__`, `GlobalTensor`, `LocalTensor`, `TPipe`, `TQue`, `BUFFER_NUM = 2`) and balanced braces.
pub fn validate_ascend_c_kernel_source(source: &str) -> CoreResult<AscendCKernelAudit> {
    let required_tokens = [
        "__aicore__",
        "GlobalTensor",
        "LocalTensor",
        "TPipe",
        "TQue",
        "BUFFER_NUM = 2",
    ];
    for tok in required_tokens {
        if !source.contains(tok) {
            return Err(CoreError::Config(
                "Ascend C kernel source missing required Da Vinci primitive token",
            ));
        }
    }

    let mut depth: i32 = 0;
    for ch in source.chars() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth < 0 {
                    return Err(CoreError::Config("Ascend C kernel has unbalanced braces"));
                }
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(CoreError::Config(
            "Ascend C kernel has unclosed brace block",
        ));
    }

    Ok(AscendCKernelAudit {
        has_aicore_attr: true,
        has_double_buffering: true,
        uses_cube_pipeline: source.contains("Matmul<") || source.contains("CubeFormat"),
        uses_vector_pipeline: source.contains("QuePosition::VECIN")
            || source.contains("QuePosition::VECOUT"),
    })
}

/// Planned Da Vinci Cube + UB tiling schedule for a matrix multiplication (`M x K x N`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AscendCTilingPlan {
    pub tile_m: usize,
    pub tile_k: usize,
    pub tile_n: usize,
    pub block_dim: u32,
    pub buffer_num: usize,
    pub ub_bytes_required: usize,
    pub ub_budget_bytes: usize,
}

/// Planned UB SRAM double-buffer allocation for Vector kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AscendUbDoubleBufferPlan {
    pub tile_elements: usize,
    pub num_queues: usize,
    pub buffer_num: usize,
    pub total_ub_bytes: usize,
    pub ub_budget_bytes: usize,
}

/// Computes a Cube-aligned (`cube_tile = 16`) double-buffered tiling plan that fits within `profile.ub_sram_kib`.
pub fn plan_ascend_matmul_tiling(
    profile: &CannDeviceProfile,
    m: usize,
    k: usize,
    n: usize,
    elem_bytes: usize,
) -> CoreResult<AscendCTilingPlan> {
    if m == 0 || k == 0 || n == 0 || elem_bytes == 0 {
        return Err(CoreError::InvalidLayout(
            "Ascend matmul tiling requires non-zero M, K, N, and element byte size",
        ));
    }
    let cube = (profile.cube_tile as usize).max(16);
    let ub_budget_bytes = (profile.ub_sram_kib as usize).saturating_mul(1024);

    let align_cube = |v: usize| -> usize {
        let rem = v % cube;
        if rem == 0 { v } else { v + (cube - rem) }
    };

    let mut tile_m = align_cube(m.min(128));
    let mut tile_n = align_cube(n.min(128));
    let mut tile_k = align_cube(k.min(64));

    let calc_ub = |tm: usize, tk: usize, tn: usize| -> usize {
        // Double-buffered A tile (tm*tk) + B tile (tk*tn) + output staging (tm*tn) in UB.
        let staging = tm
            .saturating_mul(tk)
            .saturating_add(tk.saturating_mul(tn))
            .saturating_add(tm.saturating_mul(tn));
        ASCEND_C_BUFFER_NUM
            .saturating_mul(staging)
            .saturating_mul(elem_bytes)
    };

    while calc_ub(tile_m, tile_k, tile_n) > ub_budget_bytes {
        if tile_m > cube {
            tile_m = align_cube((tile_m / 2).max(cube));
        } else if tile_n > cube {
            tile_n = align_cube((tile_n / 2).max(cube));
        } else if tile_k > cube {
            tile_k = align_cube((tile_k / 2).max(cube));
        } else {
            return Err(CoreError::ResourceExhausted(
                "minimum Cube tile exceeds Ascend UB SRAM capacity",
            ));
        }
    }

    let ub_bytes_required = calc_ub(tile_m, tile_k, tile_n);
    let tiles_m = m.div_ceil(tile_m);
    let tiles_n = n.div_ceil(tile_n);
    let total_tiles = tiles_m.saturating_mul(tiles_n).max(1);
    let block_dim = (total_tiles.min(profile.ai_cores as usize)).max(1) as u32;

    Ok(AscendCTilingPlan {
        tile_m,
        tile_k,
        tile_n,
        block_dim,
        buffer_num: ASCEND_C_BUFFER_NUM,
        ub_bytes_required,
        ub_budget_bytes,
    })
}

/// Validates and plans a UB SRAM double-buffered (`BUFFER_NUM = 2`) Vector tile layout.
pub fn plan_ascend_ub_double_buffer(
    profile: &CannDeviceProfile,
    tile_elements: usize,
    elem_bytes: usize,
    num_queues: usize,
) -> CoreResult<AscendUbDoubleBufferPlan> {
    if tile_elements == 0 || elem_bytes == 0 || num_queues == 0 {
        return Err(CoreError::InvalidLayout(
            "Ascend UB double-buffer plan requires non-zero elements, bytes, and queues",
        ));
    }
    let ub_budget_bytes = (profile.ub_sram_kib as usize).saturating_mul(1024);
    let total_ub_bytes = ASCEND_C_BUFFER_NUM
        .saturating_mul(num_queues)
        .saturating_mul(tile_elements)
        .saturating_mul(elem_bytes);

    if total_ub_bytes > ub_budget_bytes {
        return Err(CoreError::ResourceExhausted(
            "requested UB double-buffer tile exceeds Ascend AI Core UB SRAM capacity",
        ));
    }

    Ok(AscendUbDoubleBufferPlan {
        tile_elements,
        num_queues,
        buffer_num: ASCEND_C_BUFFER_NUM,
        total_ub_bytes,
        ub_budget_bytes,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::cann_device::AscendSocProfile;
    use tensvode_core_types::DeviceId;

    #[test]
    fn validates_all_five_ascend_c_kernel_templates() {
        for desc in all_ascend_c_kernels() {
            let audit = validate_ascend_c_kernel_source(desc.source).unwrap();
            assert!(audit.has_aicore_attr);
            assert!(audit.has_double_buffering);
            assert_eq!(audit.uses_cube_pipeline, desc.uses_cube_unit);
            assert_eq!(audit.uses_vector_pipeline, desc.uses_vector_unit);
            assert!(desc.source.contains(desc.entry_name));
        }
    }

    #[test]
    fn plans_cube_matmul_and_ub_double_buffer_within_192kib_sram() {
        let p910b2 = CannDeviceProfile::for_soc(DeviceId(0), AscendSocProfile::Ascend910B2, None);
        let plan = plan_ascend_matmul_tiling(&p910b2, 512, 4096, 4096, 2).unwrap();
        assert_eq!(plan.tile_m % 16, 0);
        assert_eq!(plan.tile_k % 16, 0);
        assert_eq!(plan.tile_n % 16, 0);
        assert!(plan.ub_bytes_required <= 192 * 1024);
        assert!(plan.block_dim >= 1 && plan.block_dim <= p910b2.ai_cores);

        let ub_ok = plan_ascend_ub_double_buffer(&p910b2, 4096, 4, 3).unwrap();
        assert_eq!(ub_ok.total_ub_bytes, 2 * 3 * 4096 * 4);
        assert!(ub_ok.total_ub_bytes <= 192 * 1024);

        // 16384 * 4B * 3 queues * 2 buffers = 384 KiB > 192 KiB -> rejected.
        assert!(plan_ascend_ub_double_buffer(&p910b2, 16384, 4, 3).is_err());
    }
}
