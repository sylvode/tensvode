/* C11 hermetic mock of Intel oneAPI Level Zero (`libze_loader.so.1`) and optional XMX
 * compute kernels. Compiles cleanly as a shared library on macOS (`.dylib`) and Linux (`.so`). */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    MOCK_ZE_OK = 0u,
    MOCK_ZE_ERR_NULL = 0x78000003u,
    MOCK_ZE_ERR_ARG = 0x78000004u,
    MOCK_ZE_ERR_OOM = 0x70000003u,
    MOCK_ZE_DEV_GPU = 1u,
    MOCK_ZE_FLAG_INTEGRATED = 1u
};

typedef struct {
    uint32_t stype;
    void *pNext;
    uint32_t type, vendorId, deviceId, flags, subdeviceId, coreClockRate;
    uint64_t maxMemAllocSize;
    uint32_t maxHardwareContexts, maxCommandQueuePriority, numThreadsPerEU;
    uint32_t physicalEUSimdWidth, numEUsPerSubslice, numSubslicesPerSlice, numSlices;
    uint64_t timerResolution;
    uint32_t timestampValidBits, kernelTimestampValidBits;
    uint8_t uuid[16];
    char name[256];
} MockZeDeviceProperties;

static void *const MOCK_DRV = (void *)(uintptr_t)0xD100u;
static void *const MOCK_DEV_LNL = (void *)(uintptr_t)0xDE00u;
static void *const MOCK_DEV_BMG = (void *)(uintptr_t)0xDE01u;
static void *const MOCK_CTX = (void *)(uintptr_t)0xC700u;
static void *const MOCK_CL = (void *)(uintptr_t)0xA100u;

uint32_t zeInit(uint32_t flags) {
    (void)flags;
    return MOCK_ZE_OK;
}

uint32_t zeDriverGet(uint32_t *pCount, void **phDrivers) {
    if (!pCount) return MOCK_ZE_ERR_NULL;
    if (!phDrivers) { *pCount = 1u; return MOCK_ZE_OK; }
    if (*pCount >= 1u) { phDrivers[0] = MOCK_DRV; *pCount = 1u; }
    return MOCK_ZE_OK;
}

uint32_t zeDeviceGet(void *hDriver, uint32_t *pCount, void **phDevices) {
    if (!hDriver || !pCount) return MOCK_ZE_ERR_NULL;
    if (!phDevices) { *pCount = 2u; return MOCK_ZE_OK; }
    uint32_t n = (*pCount < 2u) ? *pCount : 2u;
    if (n >= 1u) phDevices[0] = MOCK_DEV_LNL;
    if (n >= 2u) phDevices[1] = MOCK_DEV_BMG;
    *pCount = n;
    return MOCK_ZE_OK;
}

uint32_t zeDeviceGetProperties(void *hDevice, MockZeDeviceProperties *pProps) {
    if (!hDevice || !pProps) return MOCK_ZE_ERR_NULL;
    memset(pProps, 0, sizeof(*pProps));
    pProps->type = MOCK_ZE_DEV_GPU;
    pProps->vendorId = 0x8086u;
    pProps->maxHardwareContexts = 64u;
    pProps->numThreadsPerEU = 8u;
    pProps->physicalEUSimdWidth = 16u;
    pProps->timerResolution = 52u;
    pProps->timestampValidBits = 36u;
    pProps->kernelTimestampValidBits = 32u;
    if (hDevice == MOCK_DEV_LNL) {
        pProps->deviceId = 0x64A0u;
        pProps->flags = MOCK_ZE_FLAG_INTEGRATED;
        pProps->coreClockRate = 2050u;
        pProps->maxMemAllocSize = (uint64_t)32u << 30;
        pProps->numEUsPerSubslice = 8u;
        pProps->numSubslicesPerSlice = 4u;
        pProps->numSlices = 2u;
        strncpy(pProps->name, "Intel(R) Arc(TM) 140V GPU (Lunar Lake Xe2-LPG)", 255u);
        return MOCK_ZE_OK;
    }
    if (hDevice == MOCK_DEV_BMG) {
        pProps->deviceId = 0xE20Bu;
        pProps->flags = 0u;
        pProps->coreClockRate = 2670u;
        pProps->maxMemAllocSize = (uint64_t)12u << 30;
        pProps->numEUsPerSubslice = 8u;
        pProps->numSubslicesPerSlice = 4u;
        pProps->numSlices = 5u;
        strncpy(pProps->name, "Intel(R) Arc(TM) B580 Graphics (Battlemage Xe2-HPG)", 255u);
        return MOCK_ZE_OK;
    }
    return MOCK_ZE_ERR_ARG;
}

uint32_t zeContextCreate(void *hDriver, const void *desc, void **phContext) {
    if (!hDriver || !desc || !phContext) return MOCK_ZE_ERR_NULL;
    *phContext = MOCK_CTX;
    return MOCK_ZE_OK;
}

uint32_t zeContextDestroy(void *hContext) {
    return hContext ? MOCK_ZE_OK : MOCK_ZE_ERR_NULL;
}

uint32_t zeCommandListCreateImmediate(
    void *hContext, void *hDevice, const void *altdesc, void **phCommandList
) {
    if (!hContext || !hDevice || !altdesc || !phCommandList) return MOCK_ZE_ERR_NULL;
    *phCommandList = MOCK_CL;
    return MOCK_ZE_OK;
}

uint32_t zeCommandListDestroy(void *hCommandList) {
    return hCommandList ? MOCK_ZE_OK : MOCK_ZE_ERR_NULL;
}

uint32_t zeMemAllocDevice(
    void *hContext, const void *dDesc, size_t size, size_t align, void *hDevice, void **pptr
) {
    (void)align;
    if (!hContext || !dDesc || !hDevice || !pptr || size == 0u) return MOCK_ZE_ERR_ARG;
    void *p = calloc(1u, size);
    if (!p) return MOCK_ZE_ERR_OOM;
    *pptr = p;
    return MOCK_ZE_OK;
}

uint32_t zeMemAllocShared(
    void *hContext, const void *dDesc, const void *hDesc,
    size_t size, size_t align, void *hDevice, void **pptr
) {
    (void)align;
    if (!hContext || !dDesc || !hDesc || !hDevice || !pptr || size == 0u) return MOCK_ZE_ERR_ARG;
    void *p = calloc(1u, size);
    if (!p) return MOCK_ZE_ERR_OOM;
    *pptr = p;
    return MOCK_ZE_OK;
}

uint32_t zeMemFree(void *hContext, void *ptr) {
    if (!hContext) return MOCK_ZE_ERR_NULL;
    free(ptr);
    return MOCK_ZE_OK;
}

uint32_t zeCommandListAppendMemoryCopy(
    void *hCommandList, void *dstptr, const void *srcptr, size_t size,
    void *hSignalEvent, uint32_t numWaitEvents, void **phWaitEvents
) {
    (void)hSignalEvent; (void)numWaitEvents; (void)phWaitEvents;
    if (!hCommandList || !dstptr || !srcptr) return MOCK_ZE_ERR_NULL;
    memcpy(dstptr, srcptr, size);
    return MOCK_ZE_OK;
}

uint32_t zeCommandListAppendMemoryFill(
    void *hCommandList, void *ptr, const void *pattern, size_t patternSize, size_t size,
    void *hSignalEvent, uint32_t numWaitEvents, void **phWaitEvents
) {
    (void)hSignalEvent; (void)numWaitEvents; (void)phWaitEvents;
    if (!hCommandList || !ptr || !pattern || patternSize == 0u || (size % patternSize) != 0u) {
        return MOCK_ZE_ERR_ARG;
    }
    uint8_t *dst = (uint8_t *)ptr;
    const uint8_t *pat = (const uint8_t *)pattern;
    for (size_t off = 0u; off < size; off += patternSize) {
        memcpy(dst + off, pat, patternSize);
    }
    return MOCK_ZE_OK;
}

uint32_t zeCommandListHostSynchronize(void *hCommandList, uint64_t timeout) {
    (void)timeout;
    return hCommandList ? MOCK_ZE_OK : MOCK_ZE_ERR_NULL;
}

#ifndef MOCK_ZE_OMIT_PRIVATE_XMX
uint32_t tv_ze_matmul_f32(
    void *hCommandList, const float *a, const float *b, float *c,
    uint32_t m, uint32_t k, uint32_t n
) {
    if (!hCommandList || !a || !b || !c) return MOCK_ZE_ERR_NULL;
    for (uint32_t r = 0u; r < m; ++r) {
        for (uint32_t col = 0u; col < n; ++col) {
            double acc = 0.0;
            for (uint32_t p = 0u; p < k; ++p) {
                acc += (double)a[(size_t)r * k + p] * (double)b[(size_t)p * n + col];
            }
            c[(size_t)r * n + col] = (float)acc;
        }
    }
    return MOCK_ZE_OK;
}

uint32_t tv_ze_rmsnorm_f32(
    void *hCommandList, const float *x, const float *w, float *out,
    uint32_t rows, uint32_t hidden, float eps
) {
    if (!hCommandList || !x || !w || !out || hidden == 0u) return MOCK_ZE_ERR_ARG;
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *xr = x + (size_t)r * hidden;
        float *orow = out + (size_t)r * hidden;
        double sq = 0.0;
        for (uint32_t c = 0u; c < hidden; ++c) sq += (double)xr[c] * (double)xr[c];
        double inv = 1.0 / sqrt(sq / (double)hidden + (double)eps);
        for (uint32_t c = 0u; c < hidden; ++c) orow[c] = (float)((double)xr[c] * inv * (double)w[c]);
    }
    return MOCK_ZE_OK;
}
#endif
