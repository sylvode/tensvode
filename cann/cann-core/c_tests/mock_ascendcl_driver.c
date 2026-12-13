/* C11 hermetic mock of Huawei AscendCL (`libascendcl.so`) and two-phase `aclnn` workspace
 * operators. Compiles cleanly as a shared library on both macOS (`.dylib`) and Linux (`.so`)
 * so CI tests exercise the genuine dynamic `dlopen`/`dlsym` C ABI end-to-end. */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    MOCK_ACL_SUCCESS = 0,
    MOCK_ACL_ERR_INVALID = 100000,
    MOCK_ACL_ERR_OOM = 200000
};

typedef struct {
    void *data;
    uint64_t rows;
    uint64_t cols;
    uint32_t dtype_code;
    uint32_t reserved;
} AclnnTensorDesc;

typedef struct {
    int op_kind; /* 1 = mm, 2 = rmsnorm, 3 = ifa, 4 = grouped_mm, 5 = wq_bmm */
    const float *a;
    const float *b;
    float *out;
    uint64_t m;
    uint64_t k;
    uint64_t n;
    double eps;
} MockAclnnExecutor;

int aclInit(const char *configPath) {
    (void)configPath;
    return MOCK_ACL_SUCCESS;
}

int aclFinalize(void) {
    return MOCK_ACL_SUCCESS;
}

int aclrtGetDeviceCount(uint32_t *count) {
    if (!count) return MOCK_ACL_ERR_INVALID;
    *count = 2u;
    return MOCK_ACL_SUCCESS;
}

int aclrtSetDevice(int32_t deviceId) {
    return (deviceId >= 0 && deviceId < 2) ? MOCK_ACL_SUCCESS : MOCK_ACL_ERR_INVALID;
}

int aclrtResetDevice(int32_t deviceId) {
    return (deviceId >= 0 && deviceId < 2) ? MOCK_ACL_SUCCESS : MOCK_ACL_ERR_INVALID;
}

const char *aclrtGetSocName(void) {
    return "Ascend910B2";
}

int aclrtCreateContext(void **context, int32_t deviceId) {
    if (!context || deviceId < 0 || deviceId >= 2) return MOCK_ACL_ERR_INVALID;
    *context = (void *)(uintptr_t)(0xC100u + (uintptr_t)deviceId);
    return MOCK_ACL_SUCCESS;
}

int aclrtDestroyContext(void *context) {
    (void)context;
    return MOCK_ACL_SUCCESS;
}

int aclrtCreateStream(void **stream) {
    if (!stream) return MOCK_ACL_ERR_INVALID;
    *stream = (void *)(uintptr_t)0x5100u;
    return MOCK_ACL_SUCCESS;
}

int aclrtDestroyStream(void *stream) {
    (void)stream;
    return MOCK_ACL_SUCCESS;
}

int aclrtSynchronizeStream(void *stream) {
    (void)stream;
    return MOCK_ACL_SUCCESS;
}

int aclrtCreateEvent(void **event) {
    if (!event) return MOCK_ACL_ERR_INVALID;
    *event = (void *)(uintptr_t)0xE100u;
    return MOCK_ACL_SUCCESS;
}

int aclrtDestroyEvent(void *event) {
    (void)event;
    return MOCK_ACL_SUCCESS;
}

int aclrtRecordEvent(void *event, void *stream) {
    (void)event;
    (void)stream;
    return MOCK_ACL_SUCCESS;
}

int aclrtStreamWaitEvent(void *stream, void *event) {
    (void)stream;
    (void)event;
    return MOCK_ACL_SUCCESS;
}

int aclrtMalloc(void **devPtr, size_t size, int policy) {
    (void)policy;
    if (!devPtr || size == 0) return MOCK_ACL_ERR_INVALID;
    void *p = calloc(1, size);
    if (!p) return MOCK_ACL_ERR_OOM;
    *devPtr = p;
    return MOCK_ACL_SUCCESS;
}

int aclrtFree(void *devPtr) {
    free(devPtr);
    return MOCK_ACL_SUCCESS;
}

int aclrtMallocHost(void **hostPtr, size_t size) {
    if (!hostPtr || size == 0) return MOCK_ACL_ERR_INVALID;
    void *p = calloc(1, size);
    if (!p) return MOCK_ACL_ERR_OOM;
    *hostPtr = p;
    return MOCK_ACL_SUCCESS;
}

int aclrtFreeHost(void *hostPtr) {
    free(hostPtr);
    return MOCK_ACL_SUCCESS;
}

int aclrtMemcpy(void *dst, size_t destMax, const void *src, size_t count, int kind) {
    (void)kind;
    if (!dst || !src || count > destMax) return MOCK_ACL_ERR_INVALID;
    memcpy(dst, src, count);
    return MOCK_ACL_SUCCESS;
}

int aclrtMemcpyAsync(
    void *dst, size_t destMax, const void *src, size_t count, int kind, void *stream
) {
    (void)stream;
    return aclrtMemcpy(dst, destMax, src, count, kind);
}

int aclrtMemset(void *devPtr, size_t maxCount, int32_t value, size_t count) {
    if (!devPtr || count > maxCount) return MOCK_ACL_ERR_INVALID;
    memset(devPtr, (int)value, count);
    return MOCK_ACL_SUCCESS;
}

int aclrtGetMemInfo(int attr, size_t *freeMem, size_t *totalMem) {
    (void)attr;
    if (!freeMem || !totalMem) return MOCK_ACL_ERR_INVALID;
    *totalMem = (size_t)64 << 30;
    *freeMem = (size_t)60 << 30;
    return MOCK_ACL_SUCCESS;
}

static void run_mm_f32(
    const float *a, const float *b, float *c, uint64_t m, uint64_t k, uint64_t n
) {
    for (uint64_t r = 0; r < m; ++r) {
        for (uint64_t col = 0; col < n; ++col) {
            double acc = 0.0;
            for (uint64_t p = 0; p < k; ++p) {
                acc += (double)a[r * k + p] * (double)b[p * n + col];
            }
            c[r * n + col] = (float)acc;
        }
    }
}

static void run_rmsnorm_f32(
    const float *x, const float *w, float *out, uint64_t rows, uint64_t hidden, double eps
) {
    for (uint64_t r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (uint64_t j = 0; j < hidden; ++j) {
            double v = (double)x[r * hidden + j];
            sq += v * v;
        }
        double inv = 1.0 / sqrt(sq / (double)hidden + eps);
        for (uint64_t j = 0; j < hidden; ++j) {
            out[r * hidden + j] = (float)((double)x[r * hidden + j] * inv * (double)w[j]);
        }
    }
}

int tv_aclnn_mm_f32(
    const void *a, const void *b, void *c, uint32_t m, uint32_t k, uint32_t n, void *stream
) {
    (void)stream;
    if (!a || !b || !c) return MOCK_ACL_ERR_INVALID;
    run_mm_f32((const float *)a, (const float *)b, (float *)c, m, k, n);
    return MOCK_ACL_SUCCESS;
}

int tv_aclnn_rmsnorm_f32(
    const void *x, const void *w, void *out, uint32_t rows, uint32_t hidden, float eps, void *stream
) {
    (void)stream;
    if (!x || !w || !out || hidden == 0) return MOCK_ACL_ERR_INVALID;
    run_rmsnorm_f32((const float *)x, (const float *)w, (float *)out, rows, hidden, (double)eps);
    return MOCK_ACL_SUCCESS;
}

int aclnnMmGetWorkspaceSize(
    const void *self, const void *mat2, void *out, int8_t cubeMathType,
    uint64_t *workspaceSize, void **executor
) {
    (void)cubeMathType;
    if (!self || !mat2 || !out || !workspaceSize || !executor) return MOCK_ACL_ERR_INVALID;
    const AclnnTensorDesc *da = (const AclnnTensorDesc *)self;
    const AclnnTensorDesc *db = (const AclnnTensorDesc *)mat2;
    const AclnnTensorDesc *dc = (const AclnnTensorDesc *)out;
    MockAclnnExecutor *ex = (MockAclnnExecutor *)calloc(1, sizeof(MockAclnnExecutor));
    if (!ex) return MOCK_ACL_ERR_OOM;
    ex->op_kind = 1;
    ex->a = (const float *)da->data;
    ex->b = (const float *)db->data;
    ex->out = (float *)dc->data;
    ex->m = da->rows;
    ex->k = da->cols;
    ex->n = db->cols;
    *workspaceSize = 512u;
    *executor = ex;
    return MOCK_ACL_SUCCESS;
}

int aclnnMm(void *workspace, uint64_t workspaceSize, void *executor, void *stream) {
    (void)workspace;
    (void)workspaceSize;
    (void)stream;
    if (!executor) return MOCK_ACL_ERR_INVALID;
    MockAclnnExecutor *ex = (MockAclnnExecutor *)executor;
    run_mm_f32(ex->a, ex->b, ex->out, ex->m, ex->k, ex->n);
    free(ex);
    return MOCK_ACL_SUCCESS;
}

int aclnnRmsNormGetWorkspaceSize(
    const void *x, const void *gamma, double epsilon, void *y, void *rstd,
    uint64_t *workspaceSize, void **executor
) {
    (void)rstd;
    if (!x || !gamma || !y || !workspaceSize || !executor) return MOCK_ACL_ERR_INVALID;
    const AclnnTensorDesc *dx = (const AclnnTensorDesc *)x;
    const AclnnTensorDesc *dw = (const AclnnTensorDesc *)gamma;
    const AclnnTensorDesc *dy = (const AclnnTensorDesc *)y;
    MockAclnnExecutor *ex = (MockAclnnExecutor *)calloc(1, sizeof(MockAclnnExecutor));
    if (!ex) return MOCK_ACL_ERR_OOM;
    ex->op_kind = 2;
    ex->a = (const float *)dx->data;
    ex->b = (const float *)dw->data;
    ex->out = (float *)dy->data;
    ex->m = dx->rows;
    ex->k = dx->cols;
    ex->eps = epsilon;
    *workspaceSize = 512u;
    *executor = ex;
    return MOCK_ACL_SUCCESS;
}

int aclnnRmsNorm(void *workspace, uint64_t workspaceSize, void *executor, void *stream) {
    (void)workspace;
    (void)workspaceSize;
    (void)stream;
    if (!executor) return MOCK_ACL_ERR_INVALID;
    MockAclnnExecutor *ex = (MockAclnnExecutor *)executor;
    run_rmsnorm_f32(ex->a, ex->b, ex->out, ex->m, ex->k, ex->eps);
    free(ex);
    return MOCK_ACL_SUCCESS;
}

int aclnnIncreFlashAttentionV4GetWorkspaceSize(
    const void *q, const void *k, const void *v, void *out, uint64_t *workspaceSize, void **executor
) {
    (void)q; (void)k; (void)v; (void)out;
    if (!workspaceSize || !executor) return MOCK_ACL_ERR_INVALID;
    *workspaceSize = 512u;
    *executor = (void *)(uintptr_t)0xF400u;
    return MOCK_ACL_SUCCESS;
}

int aclnnIncreFlashAttentionV4(void *workspace, uint64_t workspaceSize, void *executor, void *stream) {
    (void)workspace; (void)workspaceSize; (void)stream;
    return executor ? MOCK_ACL_SUCCESS : MOCK_ACL_ERR_INVALID;
}

int aclnnGroupedMatmulV4GetWorkspaceSize(
    const void *x, const void *weight, void *out, uint64_t *workspaceSize, void **executor
) {
    (void)x; (void)weight; (void)out;
    if (!workspaceSize || !executor) return MOCK_ACL_ERR_INVALID;
    *workspaceSize = 512u;
    *executor = (void *)(uintptr_t)0x6400u;
    return MOCK_ACL_SUCCESS;
}

int aclnnGroupedMatmulV4(void *workspace, uint64_t workspaceSize, void *executor, void *stream) {
    (void)workspace; (void)workspaceSize; (void)stream;
    return executor ? MOCK_ACL_SUCCESS : MOCK_ACL_ERR_INVALID;
}

int aclnnWeightQuantBatchMatmulV2GetWorkspaceSize(
    const void *x, const void *weight, const void *antiquantScale, void *out,
    uint64_t *workspaceSize, void **executor
) {
    (void)x; (void)weight; (void)antiquantScale; (void)out;
    if (!workspaceSize || !executor) return MOCK_ACL_ERR_INVALID;
    *workspaceSize = 512u;
    *executor = (void *)(uintptr_t)0x9200u;
    return MOCK_ACL_SUCCESS;
}

int aclnnWeightQuantBatchMatmulV2(
    void *workspace, uint64_t workspaceSize, void *executor, void *stream
) {
    (void)workspace; (void)workspaceSize; (void)stream;
    return executor ? MOCK_ACL_SUCCESS : MOCK_ACL_ERR_INVALID;
}
