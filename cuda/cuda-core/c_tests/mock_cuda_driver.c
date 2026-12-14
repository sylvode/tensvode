/* C11 hermetic mock of `libcuda.so.1` implementing real host-allocated device buffers,
 * PTX module inspection (`tv_gemm_splitk_f32` & `tv_fused_add_rmsnorm_f32`), streams, events,
 * and `cuGraphLaunch` so Linux CI tests exercise the genuine dynamic C ABI end-to-end. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    MOCK_CUDA_SUCCESS = 0,
    MOCK_FUNC_GEMM = 101,
    MOCK_FUNC_RMSNORM = 102
};

int cuInit(unsigned int flags) {
    (void)flags;
    return MOCK_CUDA_SUCCESS;
}

int cuDriverGetVersion(int *driverVersion) {
    if (!driverVersion) return 1;
    *driverVersion = 12090;
    return MOCK_CUDA_SUCCESS;
}

int cuDeviceGetCount(int *count) {
    if (!count) return 1;
    *count = 2; /* Device 0: V100 SM70, Device 1: A100 SM80 */
    return MOCK_CUDA_SUCCESS;
}

int cuDeviceGet(int *device, int ordinal) {
    if (!device || ordinal < 0 || ordinal >= 2) return 1;
    *device = ordinal;
    return MOCK_CUDA_SUCCESS;
}

int cuDeviceComputeCapability(int *major, int *minor, int dev) {
    if (!major || !minor) return 1;
    if (dev == 0) {
        *major = 7;
        *minor = 0;
    } else {
        *major = 8;
        *minor = 0;
    }
    return MOCK_CUDA_SUCCESS;
}

int cuDeviceTotalMem_v2(size_t *bytes, int dev) {
    if (!bytes) return 1;
    *bytes = (dev == 0) ? ((size_t)32 << 30) : ((size_t)80 << 30);
    return MOCK_CUDA_SUCCESS;
}

int cuDeviceCanAccessPeer(int *canAccessPeer, int dev, int peerDev) {
    if (!canAccessPeer) return 1;
    *canAccessPeer = (dev != peerDev) ? 1 : 0;
    return MOCK_CUDA_SUCCESS;
}

int cuDevicePrimaryCtxRetain(size_t *pctx, int dev) {
    if (!pctx || dev < 0 || dev >= 2) return 1;
    *pctx = 0xC700u + (size_t)dev;
    return MOCK_CUDA_SUCCESS;
}

int cuDevicePrimaryCtxRelease_v2(int dev) {
    return (dev >= 0 && dev < 2) ? MOCK_CUDA_SUCCESS : 1;
}

int cuCtxSetCurrent(size_t ctx) {
    return (ctx != 0) ? MOCK_CUDA_SUCCESS : 1;
}

int cuDeviceGetName(char *name, int len, int dev) {
    if (!name || len <= 0) return 1;
    const char *src = (dev == 0) ? "Tesla V100-SXM2-32GB" : "NVIDIA A100-SXM4-80GB";
    strncpy(name, src, (size_t)(len - 1));
    name[len - 1] = '\0';
    return MOCK_CUDA_SUCCESS;
}

int cuMemGetInfo_v2(size_t *free_b, size_t *total_b) {
    if (!free_b || !total_b) return 1;
    *total_b = (size_t)32 << 30;
    *free_b = (size_t)30 << 30;
    return MOCK_CUDA_SUCCESS;
}

int cuMemcpyDtoDAsync_v2(uint64_t dstDevice, uint64_t srcDevice, size_t ByteCount, size_t hStream) {
    (void)hStream;
    if (!dstDevice || !srcDevice) return 1;
    memcpy((void *)(uintptr_t)dstDevice, (const void *)(uintptr_t)srcDevice, ByteCount);
    return MOCK_CUDA_SUCCESS;
}

int cuMemAlloc_v2(uint64_t *dptr, size_t bytesize) {
    if (!dptr || bytesize == 0) return 1;
    void *p = calloc(1, bytesize);
    if (!p) return 2;
    *dptr = (uint64_t)(uintptr_t)p;
    return MOCK_CUDA_SUCCESS;
}

int cuMemFree_v2(uint64_t dptr) {
    if (dptr != 0) {
        free((void *)(uintptr_t)dptr);
    }
    return MOCK_CUDA_SUCCESS;
}

int cuMemcpyHtoDAsync_v2(uint64_t dstDevice, const void *srcHost, size_t ByteCount, size_t hStream) {
    (void)hStream;
    if (!dstDevice || !srcHost) return 1;
    memcpy((void *)(uintptr_t)dstDevice, srcHost, ByteCount);
    return MOCK_CUDA_SUCCESS;
}

int cuMemcpyDtoHAsync_v2(void *dstHost, uint64_t srcDevice, size_t ByteCount, size_t hStream) {
    (void)hStream;
    if (!dstHost || !srcDevice) return 1;
    memcpy(dstHost, (const void *)(uintptr_t)srcDevice, ByteCount);
    return MOCK_CUDA_SUCCESS;
}

int cuMemsetD8Async(uint64_t dstDevice, unsigned char uc, size_t N, size_t hStream) {
    (void)hStream;
    if (!dstDevice) return 1;
    memset((void *)(uintptr_t)dstDevice, uc, N);
    return MOCK_CUDA_SUCCESS;
}

int cuStreamCreate(size_t *phStream, unsigned int Flags) {
    (void)Flags;
    if (!phStream) return 1;
    *phStream = 0x5100u;
    return MOCK_CUDA_SUCCESS;
}

int cuStreamSynchronize(size_t hStream) {
    (void)hStream;
    return MOCK_CUDA_SUCCESS;
}

int cuStreamWaitEvent(size_t hStream, size_t hEvent, unsigned int Flags) {
    (void)hStream;
    (void)hEvent;
    (void)Flags;
    return MOCK_CUDA_SUCCESS;
}

int cuStreamDestroy_v2(size_t hStream) {
    (void)hStream;
    return MOCK_CUDA_SUCCESS;
}

int cuEventCreate(size_t *phEvent, unsigned int Flags) {
    (void)Flags;
    if (!phEvent) return 1;
    *phEvent = 0xE100u;
    return MOCK_CUDA_SUCCESS;
}

int cuEventRecord(size_t hEvent, size_t hStream) {
    (void)hEvent;
    (void)hStream;
    return MOCK_CUDA_SUCCESS;
}

int cuEventQuery(size_t hEvent) {
    return (hEvent != 0) ? MOCK_CUDA_SUCCESS : 1;
}

int cuEventDestroy_v2(size_t hEvent) {
    (void)hEvent;
    return MOCK_CUDA_SUCCESS;
}

int cuModuleLoadData(size_t *module, const void *image) {
    if (!module || !image) return 1;
    const char *ptx = (const char *)image;
    if (strstr(ptx, ".version") == NULL || strstr(ptx, ".target") == NULL) {
        return 209; /* CUDA_ERROR_INVALID_PTX */
    }
    *module = 0x4D00u;
    return MOCK_CUDA_SUCCESS;
}

int cuModuleGetFunction(size_t *hfunc, size_t hmod, const char *name) {
    if (!hfunc || hmod == 0 || !name) return 1;
    if (strcmp(name, "tv_gemm_splitk_f32") == 0) {
        *hfunc = MOCK_FUNC_GEMM;
        return MOCK_CUDA_SUCCESS;
    }
    if (strcmp(name, "tv_fused_add_rmsnorm_f32") == 0) {
        *hfunc = MOCK_FUNC_RMSNORM;
        return MOCK_CUDA_SUCCESS;
    }
    return 500;
}

int cuModuleUnload(size_t hmod) {
    (void)hmod;
    return MOCK_CUDA_SUCCESS;
}

int cuLaunchKernel(
    size_t f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes, size_t hStream,
    void **kernelParams, void **extra
) {
    (void)gridDimX; (void)gridDimY; (void)gridDimZ;
    (void)blockDimX; (void)blockDimY; (void)blockDimZ;
    (void)sharedMemBytes; (void)hStream; (void)extra;
    if (!kernelParams) return 1;

    uint64_t ptr_a = *(uint64_t *)kernelParams[0];
    uint64_t ptr_b = *(uint64_t *)kernelParams[1];
    uint64_t ptr_c = *(uint64_t *)kernelParams[2];
    uint32_t dim_m = *(uint32_t *)kernelParams[3];
    uint32_t dim_k = *(uint32_t *)kernelParams[4];
    uint32_t dim_n = *(uint32_t *)kernelParams[5];
    float eps      = *(float *)kernelParams[6];

    const float *a = (const float *)(uintptr_t)ptr_a;
    const float *b = (const float *)(uintptr_t)ptr_b;
    float *c       = (float *)(uintptr_t)ptr_c;

    if (f == MOCK_FUNC_GEMM) {
        for (uint32_t r = 0; r < dim_m; ++r) {
            for (uint32_t col = 0; col < dim_n; ++col) {
                double acc = 0.0;
                for (uint32_t p = 0; p < dim_k; ++p) {
                    acc += (double)a[r * dim_k + p] * (double)b[p * dim_n + col];
                }
                c[r * dim_n + col] = (float)acc;
            }
        }
        return MOCK_CUDA_SUCCESS;
    }
    if (f == MOCK_FUNC_RMSNORM) {
        uint32_t rows = dim_m;
        uint32_t hidden = dim_k;
        for (uint32_t r = 0; r < rows; ++r) {
            double sq = 0.0;
            for (uint32_t j = 0; j < hidden; ++j) {
                double v = (double)a[r * hidden + j];
                sq += v * v;
            }
            double inv = 1.0 / sqrt(sq / (double)hidden + (double)eps);
            for (uint32_t j = 0; j < hidden; ++j) {
                c[r * hidden + j] = (float)((double)a[r * hidden + j] * inv * (double)b[j]);
            }
        }
        return MOCK_CUDA_SUCCESS;
    }
    return 1;
}

int cuGraphLaunch(size_t hGraphExec, size_t hStream) {
    (void)hStream;
    return (hGraphExec != 0) ? MOCK_CUDA_SUCCESS : 1;
}

int cuCtxEnablePeerAccess(size_t peerContext, unsigned int Flags) {
    (void)peerContext;
    (void)Flags;
    return MOCK_CUDA_SUCCESS;
}

int cuMemcpyPeerAsync(
    uint64_t dstDevice,
    size_t dstContext,
    uint64_t srcDevice,
    size_t srcContext,
    size_t ByteCount,
    size_t hStream
) {
    (void)dstContext;
    (void)srcContext;
    (void)hStream;
    if (!dstDevice || !srcDevice) return 1;
    memcpy((void *)(uintptr_t)dstDevice, (const void *)(uintptr_t)srcDevice, ByteCount);
    return MOCK_CUDA_SUCCESS;
}
