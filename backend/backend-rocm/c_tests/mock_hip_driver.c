/* C11 hermetic mock of AMD ROCm HIP runtime (`libamdhip64.so`) and optional Tensvode HIP kernel
 * entry points. Compiles cleanly as a shared library on both macOS (`.dylib`) and Linux (`.so`)
 * so CI tests exercise the genuine dynamic `dlopen`/`dlsym` HIP C ABI end-to-end. */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    MOCK_HIP_SUCCESS = 0,
    MOCK_HIP_ERROR_INVALID_VALUE = 1,
    MOCK_HIP_ERROR_OUT_OF_MEMORY = 2,
    MOCK_HIP_ERROR_INVALID_DEVICE = 101
};

static int g_current_device = 0;

static const char *const g_mock_devices[3] = {
    "AMD Radeon RX 9070 XT (gfx1201)",
    "AMD Ryzen AI Max+ 395 Radeon 8060S (gfx1151)",
    "AMD Instinct MI355X (gfx950)"
};

int hipGetDeviceCount(int *count) {
    if (!count) return MOCK_HIP_ERROR_INVALID_VALUE;
    *count = 3;
    return MOCK_HIP_SUCCESS;
}

int hipSetDevice(int deviceId) {
    if (deviceId < 0 || deviceId >= 3) return MOCK_HIP_ERROR_INVALID_DEVICE;
    g_current_device = deviceId;
    return MOCK_HIP_SUCCESS;
}

int hipDeviceGetName(char *name, int len, int device) {
    if (!name || len <= 0) return MOCK_HIP_ERROR_INVALID_VALUE;
    if (device < 0 || device >= 3) return MOCK_HIP_ERROR_INVALID_DEVICE;
    snprintf(name, (size_t)len, "%s", g_mock_devices[device]);
    return MOCK_HIP_SUCCESS;
}

int hipMemGetInfo(size_t *free_bytes, size_t *total_bytes) {
    if (!free_bytes || !total_bytes) return MOCK_HIP_ERROR_INVALID_VALUE;
    if (g_current_device == 0) {
        *total_bytes = (size_t)16u << 30;
        *free_bytes = (size_t)14u << 30;
    } else if (g_current_device == 1) {
        *total_bytes = (size_t)96u << 30;
        *free_bytes = (size_t)88u << 30;
    } else {
        *total_bytes = (size_t)288u << 30;
        *free_bytes = (size_t)272u << 30;
    }
    return MOCK_HIP_SUCCESS;
}

int hipMalloc(void **ptr, size_t size) {
    if (!ptr || size == 0) return MOCK_HIP_ERROR_INVALID_VALUE;
    void *mem = calloc(1, size);
    if (!mem) return MOCK_HIP_ERROR_OUT_OF_MEMORY;
    *ptr = mem;
    return MOCK_HIP_SUCCESS;
}

int hipHostMalloc(void **ptr, size_t size, unsigned int flags) {
    (void)flags;
    return hipMalloc(ptr, size);
}

int hipFree(void *ptr) {
    free(ptr);
    return MOCK_HIP_SUCCESS;
}

int hipHostFree(void *ptr) {
    free(ptr);
    return MOCK_HIP_SUCCESS;
}

int hipMemcpy(void *dst, const void *src, size_t sizeBytes, int kind) {
    if (!dst || !src || kind < 0 || kind > 3) return MOCK_HIP_ERROR_INVALID_VALUE;
    if (sizeBytes > 0) memcpy(dst, src, sizeBytes);
    return MOCK_HIP_SUCCESS;
}

int hipMemset(void *dst, int value, size_t sizeBytes) {
    if (!dst) return MOCK_HIP_ERROR_INVALID_VALUE;
    if (sizeBytes > 0) memset(dst, value, sizeBytes);
    return MOCK_HIP_SUCCESS;
}

int hipStreamCreate(void **stream) {
    if (!stream) return MOCK_HIP_ERROR_INVALID_VALUE;
    *stream = (void *)(uintptr_t)(0x48495000u + (uintptr_t)g_current_device);
    return MOCK_HIP_SUCCESS;
}

int hipStreamSynchronize(void *stream) {
    (void)stream;
    return MOCK_HIP_SUCCESS;
}

int hipStreamDestroy(void *stream) {
    (void)stream;
    return MOCK_HIP_SUCCESS;
}

int tv_hip_matmul_f32(
    const float *a, const float *b, float *out,
    uint32_t m, uint32_t k, uint32_t n, void *stream
) {
    (void)stream;
    if (!a || !b || !out || m == 0 || k == 0 || n == 0) return MOCK_HIP_ERROR_INVALID_VALUE;
    for (uint32_t row = 0; row < m; ++row) {
        for (uint32_t col = 0; col < n; ++col) {
            double acc = 0.0;
            for (uint32_t p = 0; p < k; ++p) {
                acc += (double)a[(size_t)row * k + p] * (double)b[(size_t)p * n + col];
            }
            out[(size_t)row * n + col] = (float)acc;
        }
    }
    return MOCK_HIP_SUCCESS;
}

int tv_hip_rmsnorm_f32(
    const float *x, const float *w, float *out,
    uint32_t rows, uint32_t hidden, float eps, void *stream
) {
    (void)stream;
    if (!x || !w || !out || rows == 0 || hidden == 0) return MOCK_HIP_ERROR_INVALID_VALUE;
    for (uint32_t r = 0; r < rows; ++r) {
        const float *row_in = x + (size_t)r * hidden;
        float *row_out = out + (size_t)r * hidden;
        double sum_sq = 0.0;
        for (uint32_t c = 0; c < hidden; ++c) {
            double v = (double)row_in[c];
            sum_sq += v * v;
        }
        double inv_rms = 1.0 / sqrt(sum_sq / (double)hidden + (double)eps);
        for (uint32_t c = 0; c < hidden; ++c) {
            row_out[c] = (float)((double)row_in[c] * inv_rms * (double)w[c]);
        }
    }
    return MOCK_HIP_SUCCESS;
}
