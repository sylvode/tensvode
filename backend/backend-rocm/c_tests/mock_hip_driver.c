/* C11 hermetic mock of AMD ROCm HIP runtime (`libamdhip64.so`) and HIPRTC (`libhiprtc.so`).
 * Compiles cleanly with `-shared -fPIC -std=c11 -O2 -Wall -Wextra -Werror` on macOS and Linux.
 * Exports `tv_mock_hip_driver_marker` and `tv_mock_hip_driver_version` so Rust ALWAYS classifies
 * handles backed by this library as `is_simulated = true` (incapable of minting
 * `VerifiedHardwareToken` or `HardwareGateStatus::Pass`), while implementing thread-safe fault
 * injection, allocation-kind verification (`hipFree` vs `hipHostFree`), `hiprtc` compilation,
 * `hipModuleLaunchKernel` math interpreters, and leak counters for deterministic lifecycle tests. */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    MOCK_HIP_SUCCESS = 0, MOCK_HIP_ERROR_INVALID_VALUE = 1, MOCK_HIP_ERROR_OUT_OF_MEMORY = 2,
    MOCK_HIP_ERROR_INVALID_DEVICE = 101, MOCK_HIP_ERROR_INVALID_IMAGE = 200,
    MOCK_HIP_ERROR_MAP_FAILED = 205, MOCK_HIP_ERROR_INVALID_HANDLE = 400,
    MOCK_HIP_ERROR_NOT_FOUND = 500, MOCK_HIP_ERROR_LAUNCH_FAILURE = 719,
    MOCK_HIPRTC_SUCCESS = 0, MOCK_HIPRTC_ERROR_INVALID_INPUT = 3,
    MOCK_HIPRTC_ERROR_INVALID_PROGRAM = 4, MOCK_HIPRTC_ERROR_INVALID_OPTION = 5,
    MOCK_HIPRTC_ERROR_COMPILATION = 6
};

enum {
    ATTR_CAN_MAP_HOST_MEMORY = 3, ATTR_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST = 14,
    ATTR_INTEGRATED = 16, ATTR_MANAGED_MEMORY = 24, ATTR_MAX_THREADS_PER_BLOCK = 56,
    ATTR_MULTIPROCESSOR_COUNT = 63, ATTR_PCI_BUS_ID = 67, ATTR_PCI_DEVICE_ID = 68,
    ATTR_PCI_DOMAIN_ID = 69, ATTR_MAX_SHARED_MEMORY_PER_BLOCK = 74, ATTR_WARP_SIZE = 87
};

#define MOCK_DEVICE_COUNT     5
#define MOCK_ALLOC_MAGIC_DEV  0x4849504445563031ull
#define MOCK_ALLOC_MAGIC_HOST 0x4849504853543032ull
#define MOCK_HANDLE_STREAM    0x5354524Du
#define MOCK_HANDLE_EVENT     0x45564E54u
#define MOCK_HANDLE_PROG      0x50524F47u
#define MOCK_HANDLE_MOD       0x4D4F4455u
#define MOCK_HANDLE_FUNC      0x46554E43u

typedef struct {
    const char *name; const char *gcn_arch;
    uint64_t default_total_gib; uint64_t default_free_gib;
    int warp_size; int cu_count; int integrated; int pci_bus;
} MockSkuInfo;

static const MockSkuInfo g_skus[MOCK_DEVICE_COUNT] = {
    {"AMD Radeon RX 9070 XT (gfx1201)", "gfx1201", 16, 14, 32, 64, 0, 3},
    {"AMD Ryzen AI Max+ 395 Radeon 8060S (gfx1151)", "gfx1151", 96, 88, 32, 40, 1, 193},
    {"AMD Instinct MI355X (gfx950)", "gfx950:sramecc+:xnack-", 288, 272, 64, 256, 0, 65},
    {"AMD Radeon AI PRO R9700", "gfx1201", 32, 30, 32, 64, 0, 9},
    {"AMD Instinct MI300X", "gfx942:sramecc+:xnack-", 192, 180, 64, 304, 0, 17}
};

typedef struct { uint64_t magic; size_t size; unsigned int flags; uint64_t pad; } MockAllocHdr;
typedef struct { uint32_t tag; int ordinal; unsigned int flags; int recorded; int synced; uint64_t tick; } MockObj;
typedef struct { uint32_t tag; char *source; char log[512]; uint8_t *code; size_t code_len; } MockRtcProg;
typedef struct MockFuncNode { uint32_t tag; char name[96]; struct MockFuncNode *next; } MockFuncNode;
typedef struct { uint32_t tag; char arch[32]; MockFuncNode *funcs; } MockModule;
typedef struct { char api[48]; uint32_t target_call; uint32_t seen_calls; int err_code; } MockFailRule;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local int g_tls_device = 0;
static uint64_t g_vram_free_override[MOCK_DEVICE_COUNT];
static uint64_t g_vram_total_override[MOCK_DEVICE_COUNT];
static uint64_t g_live_dev_allocs = 0, g_live_host_allocs = 0, g_live_streams = 0;
static uint64_t g_live_events = 0, g_live_modules = 0, g_kernel_launches = 0, g_event_tick = 1;
static MockFailRule g_fail_rules[8];

uint32_t tv_mock_hip_driver_marker(void) { return 0x54564D4Bu; }
int tv_mock_hip_driver_version(void) { return 60241132; }

static int check_injected_fault(const char *api) {
    int rc = MOCK_HIP_SUCCESS;
    pthread_mutex_lock(&g_mu);
    for (size_t i = 0; i < 8; ++i) {
        if (g_fail_rules[i].target_call > 0 && strcmp(g_fail_rules[i].api, api) == 0) {
            g_fail_rules[i].seen_calls += 1;
            if (g_fail_rules[i].seen_calls == g_fail_rules[i].target_call) {
                rc = g_fail_rules[i].err_code;
                g_fail_rules[i].target_call = 0;
            }
            break;
        }
    }
    pthread_mutex_unlock(&g_mu);
    return rc;
}

void mock_hip_reset_state(void) {
    pthread_mutex_lock(&g_mu);
    memset(g_fail_rules, 0, sizeof(g_fail_rules));
    memset(g_vram_free_override, 0, sizeof(g_vram_free_override));
    memset(g_vram_total_override, 0, sizeof(g_vram_total_override));
    g_live_dev_allocs = g_live_host_allocs = g_live_streams = 0;
    g_live_events = g_live_modules = g_kernel_launches = 0;
    pthread_mutex_unlock(&g_mu);
}

void mock_hip_set_fail_rule(const char *api_name, uint32_t fail_on_call_1based, int error_code) {
    if (!api_name) return;
    pthread_mutex_lock(&g_mu);
    for (size_t i = 0; i < 8; ++i) {
        if (g_fail_rules[i].target_call == 0 || strcmp(g_fail_rules[i].api, api_name) == 0) {
            snprintf(g_fail_rules[i].api, sizeof(g_fail_rules[i].api), "%s", api_name);
            g_fail_rules[i].target_call = fail_on_call_1based;
            g_fail_rules[i].seen_calls = 0;
            g_fail_rules[i].err_code = error_code;
            break;
        }
    }
    pthread_mutex_unlock(&g_mu);
}

void mock_hip_get_stats(uint64_t *da, uint64_t *ha, uint64_t *st, uint64_t *ev, uint64_t *md, uint64_t *kl) {
    pthread_mutex_lock(&g_mu);
    if (da) *da = g_live_dev_allocs;
    if (ha) *ha = g_live_host_allocs;
    if (st) *st = g_live_streams;
    if (ev) *ev = g_live_events;
    if (md) *md = g_live_modules;
    if (kl) *kl = g_kernel_launches;
    pthread_mutex_unlock(&g_mu);
}

void mock_hip_set_vram_bytes(int ordinal, uint64_t free_bytes, uint64_t total_bytes) {
    if (ordinal < 0 || ordinal >= MOCK_DEVICE_COUNT) return;
    pthread_mutex_lock(&g_mu);
    g_vram_free_override[ordinal] = free_bytes;
    g_vram_total_override[ordinal] = total_bytes;
    pthread_mutex_unlock(&g_mu);
}

const char *hipGetErrorString(int err) {
    switch (err) {
        case MOCK_HIP_SUCCESS: return "hipSuccess";
        case MOCK_HIP_ERROR_INVALID_VALUE: return "hipErrorInvalidValue";
        case MOCK_HIP_ERROR_OUT_OF_MEMORY: return "hipErrorOutOfMemory";
        case MOCK_HIP_ERROR_INVALID_DEVICE: return "hipErrorInvalidDevice";
        case MOCK_HIP_ERROR_INVALID_IMAGE: return "hipErrorInvalidImage";
        case MOCK_HIP_ERROR_MAP_FAILED: return "hipErrorMapFailed";
        case MOCK_HIP_ERROR_INVALID_HANDLE: return "hipErrorInvalidHandle";
        case MOCK_HIP_ERROR_NOT_FOUND: return "hipErrorNotFound";
        case MOCK_HIP_ERROR_LAUNCH_FAILURE: return "hipErrorLaunchFailure";
        default: return "hipErrorUnknown";
    }
}

int hipDriverGetVersion(int *v) { if (!v) return MOCK_HIP_ERROR_INVALID_VALUE; *v = 60241132; return 0; }
int hipRuntimeGetVersion(int *v) { if (!v) return MOCK_HIP_ERROR_INVALID_VALUE; *v = 60241132; return 0; }

int hipGetDeviceCount(int *count) {
    int inj = check_injected_fault("hipGetDeviceCount");
    if (inj != 0) return inj;
    if (!count) return MOCK_HIP_ERROR_INVALID_VALUE;
    *count = MOCK_DEVICE_COUNT; return MOCK_HIP_SUCCESS;
}
int hipSetDevice(int deviceId) {
    int inj = check_injected_fault("hipSetDevice");
    if (inj != 0) return inj;
    if (deviceId < 0 || deviceId >= MOCK_DEVICE_COUNT) return MOCK_HIP_ERROR_INVALID_DEVICE;
    g_tls_device = deviceId; return MOCK_HIP_SUCCESS;
}
int hipDeviceGetName(char *name, int len, int device) {
    if (!name || len <= 0) return MOCK_HIP_ERROR_INVALID_VALUE;
    if (device < 0 || device >= MOCK_DEVICE_COUNT) return MOCK_HIP_ERROR_INVALID_DEVICE;
    snprintf(name, (size_t)len, "%s", g_skus[device].name); return MOCK_HIP_SUCCESS;
}

int hipMemGetInfo(size_t *free_bytes, size_t *total_bytes) {
    int inj = check_injected_fault("hipMemGetInfo");
    if (inj != 0) return inj;
    if (!free_bytes || !total_bytes) return MOCK_HIP_ERROR_INVALID_VALUE;
    int d = g_tls_device;
    pthread_mutex_lock(&g_mu);
    uint64_t tot = g_vram_total_override[d], fr = g_vram_free_override[d];
    pthread_mutex_unlock(&g_mu);
    if (tot == 0) {
        tot = g_skus[d].default_total_gib << 30;
        fr = g_skus[d].default_free_gib << 30;
    }
    *total_bytes = (size_t)tot;
    *free_bytes = (size_t)fr;
    return MOCK_HIP_SUCCESS;
}

int hipDeviceGetAttribute(int *pi, int attr, int deviceId) {
    if (!pi) return MOCK_HIP_ERROR_INVALID_VALUE;
    if (deviceId < 0 || deviceId >= MOCK_DEVICE_COUNT) return MOCK_HIP_ERROR_INVALID_DEVICE;
    const MockSkuInfo *s = &g_skus[deviceId];
    switch (attr) {
        case ATTR_WARP_SIZE: *pi = s->warp_size; break;
        case ATTR_MULTIPROCESSOR_COUNT: *pi = s->cu_count; break;
        case ATTR_INTEGRATED:
        case ATTR_MANAGED_MEMORY:
        case ATTR_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST: *pi = s->integrated; break;
        case ATTR_CAN_MAP_HOST_MEMORY: *pi = 1; break;
        case ATTR_PCI_BUS_ID: *pi = s->pci_bus; break;
        case ATTR_MAX_THREADS_PER_BLOCK: *pi = 1024; break;
        case ATTR_MAX_SHARED_MEMORY_PER_BLOCK: *pi = 65536; break;
        default: *pi = 0; break;
    }
    return MOCK_HIP_SUCCESS;
}

int hipDeviceGetPCIBusId(char *pciBusId, int len, int device) {
    if (!pciBusId || len < 13) return MOCK_HIP_ERROR_INVALID_VALUE;
    if (device < 0 || device >= MOCK_DEVICE_COUNT) return MOCK_HIP_ERROR_INVALID_DEVICE;
    snprintf(pciBusId, (size_t)len, "0000:%02x:00.0", (unsigned)g_skus[device].pci_bus);
    return MOCK_HIP_SUCCESS;
}

int hipDeviceGetUuid(uint8_t *uuid, int device) {
    if (!uuid) return MOCK_HIP_ERROR_INVALID_VALUE;
    if (device < 0 || device >= MOCK_DEVICE_COUNT) return MOCK_HIP_ERROR_INVALID_DEVICE;
    for (int i = 0; i < 16; ++i) uuid[i] = (uint8_t)(0xA0 + device * 16 + i);
    return MOCK_HIP_SUCCESS;
}

int hipGetDevicePropertiesR0600(void *prop, int deviceId) {
    if (!prop) return MOCK_HIP_ERROR_INVALID_VALUE;
    if (deviceId < 0 || deviceId >= MOCK_DEVICE_COUNT) return MOCK_HIP_ERROR_INVALID_DEVICE;
    char *p = (char *)prop;
    memset(p, 0, 1536);
    snprintf(p, 256, "%s", g_skus[deviceId].name);
    snprintf(p + 1016, 256, "%s", g_skus[deviceId].gcn_arch);
    return MOCK_HIP_SUCCESS;
}

int hipGetDeviceProperties(void *prop, int deviceId) { return hipGetDevicePropertiesR0600(prop, deviceId); }

int hipMalloc(void **ptr, size_t size) {
    int inj = check_injected_fault("hipMalloc");
    if (inj != 0) return inj;
    if (!ptr || size == 0) return MOCK_HIP_ERROR_INVALID_VALUE;
    MockAllocHdr *hdr = (MockAllocHdr *)calloc(1, sizeof(MockAllocHdr) + size);
    if (!hdr) return MOCK_HIP_ERROR_OUT_OF_MEMORY;
    hdr->magic = MOCK_ALLOC_MAGIC_DEV;
    hdr->size = size;
    pthread_mutex_lock(&g_mu); g_live_dev_allocs += 1; pthread_mutex_unlock(&g_mu);
    *ptr = (void *)(hdr + 1);
    return MOCK_HIP_SUCCESS;
}

int hipFree(void *ptr) {
    int inj = check_injected_fault("hipFree");
    if (inj != 0) return inj;
    if (!ptr) return MOCK_HIP_SUCCESS;
    MockAllocHdr *hdr = ((MockAllocHdr *)ptr) - 1;
    if (hdr->magic != MOCK_ALLOC_MAGIC_DEV) return MOCK_HIP_ERROR_INVALID_VALUE;
    hdr->magic = 0;
    free(hdr);
    pthread_mutex_lock(&g_mu); if (g_live_dev_allocs > 0) g_live_dev_allocs -= 1; pthread_mutex_unlock(&g_mu);
    return MOCK_HIP_SUCCESS;
}

int hipHostMalloc(void **ptr, size_t size, unsigned int flags) {
    int inj = check_injected_fault("hipHostMalloc");
    if (inj != 0) return inj;
    if (!ptr || size == 0) return MOCK_HIP_ERROR_INVALID_VALUE;
    MockAllocHdr *hdr = (MockAllocHdr *)calloc(1, sizeof(MockAllocHdr) + size);
    if (!hdr) return MOCK_HIP_ERROR_OUT_OF_MEMORY;
    hdr->magic = MOCK_ALLOC_MAGIC_HOST;
    hdr->size = size;
    hdr->flags = flags;
    pthread_mutex_lock(&g_mu); g_live_host_allocs += 1; pthread_mutex_unlock(&g_mu);
    *ptr = (void *)(hdr + 1);
    return MOCK_HIP_SUCCESS;
}

int hipHostFree(void *ptr) {
    int inj = check_injected_fault("hipHostFree");
    if (inj != 0) return inj;
    if (!ptr) return MOCK_HIP_SUCCESS;
    MockAllocHdr *hdr = ((MockAllocHdr *)ptr) - 1;
    if (hdr->magic != MOCK_ALLOC_MAGIC_HOST) return MOCK_HIP_ERROR_INVALID_VALUE;
    hdr->magic = 0;
    free(hdr);
    pthread_mutex_lock(&g_mu); if (g_live_host_allocs > 0) g_live_host_allocs -= 1; pthread_mutex_unlock(&g_mu);
    return MOCK_HIP_SUCCESS;
}

int hipHostGetDevicePointer(void **devPtr, void *hstPtr, unsigned int flags) {
    int inj = check_injected_fault("hipHostGetDevicePointer");
    if (inj != 0) return inj;
    if (!devPtr || !hstPtr || flags != 0) return MOCK_HIP_ERROR_INVALID_VALUE;
    MockAllocHdr *hdr = ((MockAllocHdr *)hstPtr) - 1;
    if (hdr->magic != MOCK_ALLOC_MAGIC_HOST || (hdr->flags & 0x02u) == 0u) return MOCK_HIP_ERROR_MAP_FAILED;
    *devPtr = hstPtr;
    return MOCK_HIP_SUCCESS;
}

int hipMemcpy(void *dst, const void *src, size_t sizeBytes, int kind) {
    int inj = check_injected_fault("hipMemcpy");
    if (inj != 0) return inj;
    if (!dst || !src || kind < 0 || kind > 4) return MOCK_HIP_ERROR_INVALID_VALUE;
    if (sizeBytes > 0 && dst != src) memmove(dst, src, sizeBytes);
    return MOCK_HIP_SUCCESS;
}

int hipMemcpyAsync(void *dst, const void *src, size_t sizeBytes, int kind, void *stream) {
    (void)stream;
    int inj = check_injected_fault("hipMemcpyAsync");
    return (inj != 0) ? inj : hipMemcpy(dst, src, sizeBytes, kind);
}

int hipMemset(void *dst, int value, size_t sizeBytes) {
    int inj = check_injected_fault("hipMemset");
    if (inj != 0) return inj;
    if (!dst) return MOCK_HIP_ERROR_INVALID_VALUE;
    if (sizeBytes > 0) memset(dst, value, sizeBytes);
    return MOCK_HIP_SUCCESS;
}

int hipMemsetAsync(void *dst, int value, size_t sizeBytes, void *stream) {
    (void)stream;
    return hipMemset(dst, value, sizeBytes);
}

int hipStreamCreate(void **stream) {
    int inj = check_injected_fault("hipStreamCreate");
    if (inj != 0) return inj;
    if (!stream) return MOCK_HIP_ERROR_INVALID_VALUE;
    MockObj *obj = (MockObj *)calloc(1, sizeof(MockObj));
    if (!obj) return MOCK_HIP_ERROR_OUT_OF_MEMORY;
    obj->tag = MOCK_HANDLE_STREAM;
    obj->ordinal = g_tls_device;
    pthread_mutex_lock(&g_mu); g_live_streams += 1; pthread_mutex_unlock(&g_mu);
    *stream = obj;
    return MOCK_HIP_SUCCESS;
}

int hipStreamSynchronize(void *stream) {
    int inj = check_injected_fault("hipStreamSynchronize");
    if (inj != 0) return inj;
    if (stream && ((MockObj *)stream)->tag != MOCK_HANDLE_STREAM) return MOCK_HIP_ERROR_INVALID_HANDLE;
    return MOCK_HIP_SUCCESS;
}

int hipStreamDestroy(void *stream) {
    int inj = check_injected_fault("hipStreamDestroy");
    if (inj != 0) return inj;
    if (!stream) return MOCK_HIP_SUCCESS;
    MockObj *obj = (MockObj *)stream;
    if (obj->tag != MOCK_HANDLE_STREAM) return MOCK_HIP_ERROR_INVALID_HANDLE;
    obj->tag = 0;
    free(obj);
    pthread_mutex_lock(&g_mu); if (g_live_streams > 0) g_live_streams -= 1; pthread_mutex_unlock(&g_mu);
    return MOCK_HIP_SUCCESS;
}

int hipEventCreateWithFlags(void **event, unsigned int flags) {
    int inj = check_injected_fault("hipEventCreateWithFlags");
    if (inj != 0) return inj;
    if (!event) return MOCK_HIP_ERROR_INVALID_VALUE;
    MockObj *obj = (MockObj *)calloc(1, sizeof(MockObj));
    if (!obj) return MOCK_HIP_ERROR_OUT_OF_MEMORY;
    obj->tag = MOCK_HANDLE_EVENT;
    obj->ordinal = g_tls_device;
    obj->flags = flags;
    pthread_mutex_lock(&g_mu); g_live_events += 1; pthread_mutex_unlock(&g_mu);
    *event = obj;
    return MOCK_HIP_SUCCESS;
}

int hipEventCreate(void **event) { return hipEventCreateWithFlags(event, 0u); }

int hipEventRecord(void *event, void *stream) {
    int inj = check_injected_fault("hipEventRecord");
    if (inj != 0) return inj;
    if (!event || ((MockObj *)event)->tag != MOCK_HANDLE_EVENT) return MOCK_HIP_ERROR_INVALID_HANDLE;
    if (stream && ((MockObj *)stream)->tag != MOCK_HANDLE_STREAM) return MOCK_HIP_ERROR_INVALID_HANDLE;
    MockObj *ev = (MockObj *)event;
    pthread_mutex_lock(&g_mu); ev->tick = g_event_tick++; pthread_mutex_unlock(&g_mu);
    ev->recorded = 1;
    ev->synced = 0;
    return MOCK_HIP_SUCCESS;
}

int hipEventSynchronize(void *event) {
    int inj = check_injected_fault("hipEventSynchronize");
    if (inj != 0) return inj;
    if (!event || ((MockObj *)event)->tag != MOCK_HANDLE_EVENT) return MOCK_HIP_ERROR_INVALID_HANDLE;
    MockObj *ev = (MockObj *)event;
    if (!ev->recorded) return MOCK_HIP_ERROR_INVALID_VALUE;
    ev->synced = 1;
    return MOCK_HIP_SUCCESS;
}

int hipEventElapsedTime(float *ms, void *start, void *stop) {
    if (!ms || !start || !stop) return MOCK_HIP_ERROR_INVALID_VALUE;
    MockObj *s = (MockObj *)start, *e = (MockObj *)stop;
    if (s->tag != MOCK_HANDLE_EVENT || e->tag != MOCK_HANDLE_EVENT) return MOCK_HIP_ERROR_INVALID_HANDLE;
    if (!s->recorded || !e->recorded || !e->synced) return MOCK_HIP_ERROR_INVALID_VALUE;
    if ((s->flags & 0x2u) != 0u || (e->flags & 0x2u) != 0u) return MOCK_HIP_ERROR_INVALID_HANDLE;
    *ms = (e->tick >= s->tick) ? (0.025f * (float)(e->tick - s->tick)) : 0.0f;
    return MOCK_HIP_SUCCESS;
}

int hipEventDestroy(void *event) {
    int inj = check_injected_fault("hipEventDestroy");
    if (inj != 0) return inj;
    if (!event) return MOCK_HIP_SUCCESS;
    MockObj *ev = (MockObj *)event;
    if (ev->tag != MOCK_HANDLE_EVENT) return MOCK_HIP_ERROR_INVALID_HANDLE;
    ev->tag = 0;
    free(ev);
    pthread_mutex_lock(&g_mu); if (g_live_events > 0) g_live_events -= 1; pthread_mutex_unlock(&g_mu);
    return MOCK_HIP_SUCCESS;
}

/* ============================ HIPRTC Mock Compiler ============================ */

int hiprtcVersion(int *major, int *minor) {
    if (!major || !minor) return MOCK_HIPRTC_ERROR_INVALID_INPUT;
    *major = 6; *minor = 2;
    return MOCK_HIPRTC_SUCCESS;
}

const char *hiprtcGetErrorString(int result) {
    switch (result) {
        case MOCK_HIPRTC_SUCCESS: return "HIPRTC_SUCCESS";
        case MOCK_HIPRTC_ERROR_INVALID_INPUT: return "HIPRTC_ERROR_INVALID_INPUT";
        case MOCK_HIPRTC_ERROR_INVALID_PROGRAM: return "HIPRTC_ERROR_INVALID_PROGRAM";
        case MOCK_HIPRTC_ERROR_INVALID_OPTION: return "HIPRTC_ERROR_INVALID_OPTION";
        case MOCK_HIPRTC_ERROR_COMPILATION: return "HIPRTC_ERROR_COMPILATION";
        default: return "HIPRTC_ERROR_INTERNAL";
    }
}

int hiprtcCreateProgram(
    void **prog, const char *src, const char *name,
    int numHeaders, const char *const *headers, const char *const *includeNames
) {
    (void)name; (void)numHeaders; (void)headers; (void)includeNames;
    if (!prog || !src) return MOCK_HIPRTC_ERROR_INVALID_INPUT;
    MockRtcProg *p = (MockRtcProg *)calloc(1, sizeof(MockRtcProg));
    if (!p) return 1;
    p->tag = MOCK_HANDLE_PROG;
    size_t len = strlen(src);
    p->source = (char *)malloc(len + 1);
    if (!p->source) { free(p); return 1; }
    memcpy(p->source, src, len + 1);
    *prog = p;
    return MOCK_HIPRTC_SUCCESS;
}

int hiprtcCompileProgram(void *prog_raw, int numOptions, const char *const *options) {
    int inj = check_injected_fault("hiprtcCompileProgram");
    if (inj != 0) return inj;
    MockRtcProg *p = (MockRtcProg *)prog_raw;
    if (!p || p->tag != MOCK_HANDLE_PROG) return MOCK_HIPRTC_ERROR_INVALID_PROGRAM;

    const char *arch = NULL;
    for (int i = 0; i < numOptions; ++i) {
        if (options && options[i] && strncmp(options[i], "--gpu-architecture=gfx", 22) == 0) arch = options[i] + 19;
    }
    if (!arch) {
        snprintf(p->log, sizeof(p->log), "error: missing --gpu-architecture=gfx* option");
        return MOCK_HIPRTC_ERROR_INVALID_OPTION;
    }
    if (strstr(p->source, "#include") != NULL) {
        snprintf(p->log, sizeof(p->log), "error: external #include forbidden in zero-header HIPRTC");
        return MOCK_HIPRTC_ERROR_COMPILATION;
    }
    int braces = 0;
    for (const char *c = p->source; *c; ++c) {
        if (*c == '{') braces++;
        else if (*c == '}') { braces--; if (braces < 0) break; }
    }
    if (braces != 0 || strstr(p->source, "__global__") == NULL) {
        snprintf(p->log, sizeof(p->log), "error: unbalanced braces or missing __global__ entry");
        return MOCK_HIPRTC_ERROR_COMPILATION;
    }

    char out_buf[4096];
    size_t pos = (size_t)snprintf(out_buf, sizeof(out_buf), "TVMCK1\n%s\n", arch);
    const char *scan = p->source;
    while ((scan = strstr(scan, "__global__")) != NULL) {
        scan += 10;
        const char *v = strstr(scan, "void");
        if (!v) break;
        v += 4;
        while (*v == ' ' || *v == '\t' || *v == '\n') v++;
        const char *end = v;
        while ((*end >= 'a' && *end <= 'z') || (*end >= 'A' && *end <= 'Z')
               || (*end >= '0' && *end <= '9') || *end == '_') end++;
        if (end > v && pos + (size_t)(end - v) + 2 < sizeof(out_buf)) {
            memcpy(out_buf + pos, v, (size_t)(end - v));
            pos += (size_t)(end - v);
            out_buf[pos++] = '\n';
            out_buf[pos] = '\0';
        }
        scan = end;
    }
    free(p->code);
    p->code = (uint8_t *)malloc(pos + 1);
    if (!p->code) return 1;
    memcpy(p->code, out_buf, pos + 1);
    p->code_len = pos + 1;
    snprintf(p->log, sizeof(p->log), "compiled cleanly for %s", arch);
    return MOCK_HIPRTC_SUCCESS;
}

int hiprtcGetProgramLogSize(void *pr, size_t *sz) {
    MockRtcProg *p = (MockRtcProg *)pr;
    if (!p || p->tag != MOCK_HANDLE_PROG || !sz) return MOCK_HIPRTC_ERROR_INVALID_PROGRAM;
    *sz = strlen(p->log) + 1; return MOCK_HIPRTC_SUCCESS;
}
int hiprtcGetProgramLog(void *pr, char *dst) {
    MockRtcProg *p = (MockRtcProg *)pr;
    if (!p || p->tag != MOCK_HANDLE_PROG || !dst) return MOCK_HIPRTC_ERROR_INVALID_PROGRAM;
    memcpy(dst, p->log, strlen(p->log) + 1); return MOCK_HIPRTC_SUCCESS;
}
int hiprtcGetCodeSize(void *pr, size_t *sz) {
    MockRtcProg *p = (MockRtcProg *)pr;
    if (!p || p->tag != MOCK_HANDLE_PROG || !sz || !p->code) return MOCK_HIPRTC_ERROR_INVALID_PROGRAM;
    *sz = p->code_len; return MOCK_HIPRTC_SUCCESS;
}
int hiprtcGetCode(void *pr, char *dst) {
    MockRtcProg *p = (MockRtcProg *)pr;
    if (!p || p->tag != MOCK_HANDLE_PROG || !dst || !p->code) return MOCK_HIPRTC_ERROR_INVALID_PROGRAM;
    memcpy(dst, p->code, p->code_len); return MOCK_HIPRTC_SUCCESS;
}
int hiprtcDestroyProgram(void **prog_ptr) {
    if (!prog_ptr || !*prog_ptr) return MOCK_HIPRTC_ERROR_INVALID_PROGRAM;
    MockRtcProg *p = (MockRtcProg *)(*prog_ptr);
    if (p->tag != MOCK_HANDLE_PROG) return MOCK_HIPRTC_ERROR_INVALID_PROGRAM;
    p->tag = 0; free(p->source); free(p->code); free(p); *prog_ptr = NULL;
    return MOCK_HIPRTC_SUCCESS;
}

/* ======================== HIP Module & Math Interpreter ======================== */

int hipModuleLoadData(void **module_out, const void *image) {
    int inj = check_injected_fault("hipModuleLoadData");
    if (inj != 0) return inj;
    if (!module_out || !image) return MOCK_HIP_ERROR_INVALID_VALUE;
    const char *txt = (const char *)image;
    if (strncmp(txt, "TVMCK1\n", 7) != 0) return MOCK_HIP_ERROR_INVALID_IMAGE;

    MockModule *m = (MockModule *)calloc(1, sizeof(MockModule));
    if (!m) return MOCK_HIP_ERROR_OUT_OF_MEMORY;
    m->tag = MOCK_HANDLE_MOD;

    const char *cur = txt + 7, *nl = strchr(cur, '\n');
    if (!nl) { free(m); return MOCK_HIP_ERROR_INVALID_IMAGE; }
    size_t alen = (size_t)(nl - cur);
    if (alen >= sizeof(m->arch)) alen = sizeof(m->arch) - 1;
    memcpy(m->arch, cur, alen);
    cur = nl + 1;

    while (*cur && (nl = strchr(cur, '\n')) != NULL) {
        size_t klen = (size_t)(nl - cur);
        if (klen > 0 && klen < 95) {
            MockFuncNode *fn = (MockFuncNode *)calloc(1, sizeof(MockFuncNode));
            if (fn) {
                fn->tag = MOCK_HANDLE_FUNC;
                memcpy(fn->name, cur, klen);
                fn->name[klen] = '\0';
                fn->next = m->funcs;
                m->funcs = fn;
            }
        }
        cur = nl + 1;
    }
    pthread_mutex_lock(&g_mu); g_live_modules += 1; pthread_mutex_unlock(&g_mu);
    *module_out = m;
    return MOCK_HIP_SUCCESS;
}

int hipModuleGetFunction(void **func_out, void *mod_raw, const char *kname) {
    if (!func_out || !mod_raw || !kname) return MOCK_HIP_ERROR_INVALID_VALUE;
    MockModule *m = (MockModule *)mod_raw;
    if (m->tag != MOCK_HANDLE_MOD) return MOCK_HIP_ERROR_INVALID_HANDLE;
    for (MockFuncNode *fn = m->funcs; fn; fn = fn->next) {
        if (strcmp(fn->name, kname) == 0) { *func_out = fn; return MOCK_HIP_SUCCESS; }
    }
    return MOCK_HIP_ERROR_NOT_FOUND;
}

int hipModuleUnload(void *mod_raw) {
    int inj = check_injected_fault("hipModuleUnload");
    if (inj != 0) return inj;
    if (!mod_raw) return MOCK_HIP_SUCCESS;
    MockModule *m = (MockModule *)mod_raw;
    if (m->tag != MOCK_HANDLE_MOD) return MOCK_HIP_ERROR_INVALID_HANDLE;
    m->tag = 0;
    for (MockFuncNode *c = m->funcs, *nx = NULL; c; c = nx) { nx = c->next; c->tag = 0; free(c); }
    free(m);
    pthread_mutex_lock(&g_mu); if (g_live_modules > 0) g_live_modules -= 1; pthread_mutex_unlock(&g_mu);
    return MOCK_HIP_SUCCESS;
}

static float m_bits_to_f32(uint32_t u) { float f = 0.0f; memcpy(&f, &u, sizeof(float)); return f; }
static float m_bf16_to_f32(uint16_t b) { return m_bits_to_f32(((uint32_t)b) << 16); }

static float m_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16, exp = (uint32_t)((h >> 10) & 0x1fu), mant = (uint32_t)(h & 0x03ffu);
    if (exp == 0u) {
        if (mant == 0u) return m_bits_to_f32(sign);
        int e = -14;
        while ((mant & 0x0400u) == 0u) { mant <<= 1; e -= 1; }
        return m_bits_to_f32(sign | ((uint32_t)(e + 127) << 23) | ((mant & 0x03ffu) << 13));
    }
    if (exp == 31u) return m_bits_to_f32(sign | (0xffu << 23) | (mant << 13));
    return m_bits_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

static const float g_nf4_lut[16] = {
    -1.0f, -0.6961928f, -0.52507305f, -0.3949175f, -0.28444138f, -0.18477343f, -0.09105004f, 0.0f,
    0.0795803f, 0.1609302f, 0.2461123f, 0.33791524f, 0.44070983f, 0.562617f, 0.72295684f, 1.0f
};

#define ARG_PTR(T, idx) ((T)(uintptr_t)(*(uint64_t *)kp[(idx)]))
#define ARG_U32(idx)    (*(uint32_t *)kp[(idx)])
#define ARG_U64(idx)    (*(uint64_t *)kp[(idx)])
#define ARG_F32(idx)    (*(float *)kp[(idx)])

static void exec_rmsnorm(const float *x, const float *w, float *out, uint32_t rows, uint32_t h, float eps) {
    for (uint32_t r = 0; r < rows; ++r) {
        const float *ri = x + (size_t)r * h;
        float *ro = out + (size_t)r * h;
        double sq = 0.0;
        for (uint32_t c = 0; c < h; ++c) sq += (double)ri[c] * (double)ri[c];
        double inv = 1.0 / sqrt(sq / (double)h + (double)eps);
        for (uint32_t c = 0; c < h; ++c) ro[c] = (float)((double)ri[c] * inv * (double)w[c]);
    }
}

static void exec_gemv_bf16(const uint16_t *w, const float *x, float *out, uint32_t rows, uint32_t cols) {
    for (uint32_t r = 0; r < rows; ++r) {
        const uint16_t *wr = w + (size_t)r * cols;
        float acc = 0.0f;
        for (uint32_t c = 0; c < cols; ++c) acc += m_bf16_to_f32(wr[c]) * x[c];
        out[r] = acc;
    }
}

static int dispatch_mock_kernel(const char *k, void **kp) {
    if (strcmp(k, "tv_rocm_self_test_fma_f32") == 0) {
        const float *a = ARG_PTR(const float *, 0), *b = ARG_PTR(const float *, 1);
        float *out = ARG_PTR(float *, 2), sc = ARG_F32(3);
        uint32_t n = ARG_U32(4);
        for (uint32_t i = 0; i < n; ++i) out[i] = a[i] * sc + b[i];
        return 0;
    }
    if (strcmp(k, "tv_rocm_matmul_f32") == 0) {
        const float *a = ARG_PTR(const float *, 0), *b = ARG_PTR(const float *, 1);
        float *out = ARG_PTR(float *, 2);
        uint32_t m = ARG_U32(3), kk = ARG_U32(4), n = ARG_U32(5);
        for (uint32_t r = 0; r < m; ++r) {
            for (uint32_t c = 0; c < n; ++c) {
                double acc = 0.0;
                for (uint32_t p = 0; p < kk; ++p) acc += (double)a[(size_t)r * kk + p] * (double)b[(size_t)p * n + c];
                out[(size_t)r * n + c] = (float)acc;
            }
        }
        return 0;
    }
    if (strcmp(k, "tv_rocm_gemv_bf16_f32") == 0 || strcmp(k, "tv_ink2_gemv_bf16") == 0) {
        exec_gemv_bf16(ARG_PTR(const uint16_t *, 0), ARG_PTR(const float *, 1),
                       ARG_PTR(float *, 2), ARG_U32(3), ARG_U32(4));
        return 0;
    }
    if (strcmp(k, "tv_rocm_gemm_bf16_f32") == 0) {
        const float *x = ARG_PTR(const float *, 0), *bias = ARG_PTR(const float *, 2);
        const uint16_t *w = ARG_PTR(const uint16_t *, 1);
        float *out = ARG_PTR(float *, 3);
        uint32_t m = ARG_U32(4), n = ARG_U32(5), kk = ARG_U32(6), hb = ARG_U32(7);
        for (uint32_t r = 0; r < m; ++r) {
            for (uint32_t c = 0; c < n; ++c) {
                float acc = 0.0f;
                for (uint32_t p = 0; p < kk; ++p) acc += x[(size_t)r * kk + p] * m_bf16_to_f32(w[(size_t)c * kk + p]);
                if (hb && bias) acc += bias[c];
                out[(size_t)r * n + c] = acc;
            }
        }
        return 0;
    }
    if (strcmp(k, "tv_rocm_rmsnorm_f32") == 0 || strcmp(k, "tv_ink2_rmsnorm_f32") == 0) {
        exec_rmsnorm(ARG_PTR(const float *, 0), ARG_PTR(const float *, 1),
                     ARG_PTR(float *, 2), ARG_U32(3), ARG_U32(4), ARG_F32(5));
        return 0;
    }
    if (strcmp(k, "tv_rocm_swiglu_f32") == 0) {
        const float *g = ARG_PTR(const float *, 0), *u = ARG_PTR(const float *, 1);
        float *o = ARG_PTR(float *, 2);
        uint32_t n = ARG_U32(3);
        for (uint32_t i = 0; i < n; ++i) o[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
        return 0;
    }
    if (strcmp(k, "tv_rocm_elementwise_add_f32") == 0) {
        const float *a = ARG_PTR(const float *, 0), *b = ARG_PTR(const float *, 1);
        float *o = ARG_PTR(float *, 2);
        uint32_t n = ARG_U32(3);
        for (uint32_t i = 0; i < n; ++i) o[i] = a[i] + b[i];
        return 0;
    }
    if (strcmp(k, "tv_rocm_strix_halo_unified_axpy") == 0) {
        const float *s = ARG_PTR(const float *, 0);
        float *d = ARG_PTR(float *, 1), sc = ARG_F32(2);
        uint32_t n = ARG_U32(3);
        for (uint32_t i = 0; i < n; ++i) d[i] = sc * s[i] + d[i];
        return 0;
    }
    if (strcmp(k, "tv_rocm_rope_f32") == 0) {
        const float *x = ARG_PTR(const float *, 0);
        const uint32_t *pos = ARG_PTR(const uint32_t *, 1);
        float *out = ARG_PTR(float *, 2), theta = ARG_F32(6);
        uint32_t bt = ARG_U32(3), nh = ARG_U32(4), hd = ARG_U32(5), half = hd >> 1;
        for (uint32_t t = 0; t < bt; ++t) {
            for (uint32_t h = 0; h < nh; ++h) {
                size_t base = ((size_t)t * nh + h) * hd;
                for (uint32_t i = 0; i < half; ++i) {
                    float ang = (float)pos[t] * expf(-(float)(2u * i) / (float)hd * logf(theta));
                    float c = cosf(ang), s = sinf(ang), x0 = x[base + i], x1 = x[base + half + i];
                    out[base + i] = x0 * c - x1 * s;
                    out[base + half + i] = x1 * c + x0 * s;
                }
            }
        }
        return 0;
    }
    if (strcmp(k, "tv_rocm_log_softmax_f32") == 0) {
        const float *in = ARG_PTR(const float *, 0);
        float *out = ARG_PTR(float *, 1);
        uint32_t rows = ARG_U32(2), cols = ARG_U32(3);
        for (uint32_t r = 0; r < rows; ++r) {
            const float *ri = in + (size_t)r * cols;
            float *ro = out + (size_t)r * cols, mx = ri[0];
            for (uint32_t c = 1; c < cols; ++c) if (ri[c] > mx) mx = ri[c];
            double sm = 0.0;
            for (uint32_t c = 0; c < cols; ++c) sm += (double)expf(ri[c] - mx);
            float lse = mx + logf((float)sm);
            for (uint32_t c = 0; c < cols; ++c) ro[c] = ri[c] - lse;
        }
        return 0;
    }
    if (strcmp(k, "tv_rocm_causal_gqa_f32") == 0) {
        const float *q = ARG_PTR(const float *, 0), *kc = ARG_PTR(const float *, 1), *vc = ARG_PTR(const float *, 2);
        const float *sb = ARG_PTR(const float *, 3), *rq = ARG_PTR(const float *, 4), *rb = ARG_PTR(const float *, 5);
        const float *gl = ARG_PTR(const float *, 6);
        float *out = ARG_PTR(float *, 7), sc = ARG_F32(18);
        uint32_t bs = ARG_U32(8), sl = ARG_U32(9), qp = ARG_U32(10), nq = ARG_U32(11), nkv = ARG_U32(12);
        uint32_t hd = ARG_U32(13), win = ARG_U32(14), dr = ARG_U32(15), re = ARG_U32(16), fl = ARG_U32(17);
        uint32_t grp = (nq / nkv) ? (nq / nkv) : 1u, ve = (qp + 1u < sl) ? (qp + 1u) : sl;
        uint32_t ws = (win > 0u && ve > win) ? (ve - win) : 0u;
        for (uint32_t bh = 0; bh < bs * nq; ++bh) {
            uint32_t b = bh / nq, h = bh % nq, kh = (h / grp < nkv) ? (h / grp) : (nkv - 1u);
            float sink_h = ((fl & 2u) && sb) ? sb[bh] : 0.0f;
            for (uint32_t d = 0; d < hd; ++d) {
                float m = (fl & 1u) ? 0.0f : -1.0e30f, l = (fl & 1u) ? 1.0f : 0.0f, acc = 0.0f;
                for (uint32_t p = ws; p < ve; ++p) {
                    size_t ko = (((size_t)b * sl + p) * nkv + kh) * hd;
                    float dot = 0.0f, rt = 0.0f;
                    for (uint32_t i = 0; i < hd; ++i) dot += q[(size_t)bh * hd + i] * kc[ko + i];
                    uint32_t dist = (qp >= p) ? (qp - p) : 0u;
                    if ((fl & 4u) && rq && rb && dist < re) {
                        for (uint32_t r = 0; r < dr; ++r) rt += rq[(size_t)bh * dr + r] * rb[(size_t)dist * dr + r];
                    }
                    float s = dot * sc + rt - sink_h, mn = (s > m) ? s : m;
                    float al = expf(m - mn), be = expf(s - mn);
                    l = l * al + be; acc = acc * al + be * vc[ko + d]; m = mn;
                }
                float val = (l > 0.0f) ? (acc / l) : 0.0f;
                if ((fl & 8u) && gl) val *= 1.0f / (1.0f + expf(-gl[(size_t)bh * hd + d]));
                out[(size_t)bh * hd + d] = val;
            }
        }
        return 0;
    }
    if (strcmp(k, "tv_rocm_sym_int4_g32_gemv_w4a16") == 0 || strcmp(k, "tv_rocm_sym_int4_g32_gemm_w4a16") == 0) {
        int is_gemm = (strcmp(k, "tv_rocm_sym_int4_g32_gemm_w4a16") == 0);
        const uint8_t *pc = ARG_PTR(const uint8_t *, 0);
        const uint16_t *sc = ARG_PTR(const uint16_t *, 1), *x = ARG_PTR(const uint16_t *, 2);
        const float *bias = ARG_PTR(const float *, 3);
        float *y = ARG_PTR(float *, 4);
        uint32_t bm = is_gemm ? ARG_U32(5) : 1u, nr = ARG_U32(is_gemm ? 6 : 5);
        uint32_t kc = ARG_U32(is_gemm ? 7 : 6), gpr = ARG_U32(is_gemm ? 8 : 7), hb = ARG_U32(is_gemm ? 9 : 8);
        for (uint32_t m = 0; m < bm; ++m) {
            const uint16_t *xr = x + (size_t)m * kc;
            for (uint32_t r = 0; r < nr; ++r) {
                double acc = 0.0;
                for (uint32_t g = 0; g < gpr; ++g) {
                    size_t gi = (size_t)r * gpr + g;
                    const uint8_t *raw = pc + gi * 16u;
                    uint32_t bc = g * 32u, vl = (kc - bc < 32u) ? (kc - bc) : 32u;
                    double gs = 0.0;
                    for (uint32_t p = 0; p < vl; ++p) {
                        uint8_t b = raw[p >> 1];
                        uint32_t nib = (p & 1u) ? ((b >> 4) & 0x0fu) : (b & 0x0fu);
                        int q = (nib & 8u) ? ((int)nib - 16) : (int)nib;
                        gs += (double)q * (double)m_f16_to_f32(xr[bc + p]);
                    }
                    acc += gs * (double)m_f16_to_f32(sc[gi]);
                }
                if (hb && bias) acc += (double)bias[r];
                y[(size_t)m * nr + r] = (float)acc;
            }
        }
        return 0;
    }
    if (strcmp(k, "tv_rocm_sym_int4_g32_table_gather") == 0) {
        const uint8_t *pc = ARG_PTR(const uint8_t *, 0);
        const uint16_t *sc = ARG_PTR(const uint16_t *, 1);
        const uint32_t *idx = ARG_PTR(const uint32_t *, 2);
        float *out = ARG_PTR(float *, 3);
        uint32_t *oob = ARG_PTR(uint32_t *, 4);
        uint32_t gc = ARG_U32(5), tr = ARG_U32(6), kc = ARG_U32(7), gpr = ARG_U32(8);
        for (uint32_t i = 0; i < gc; ++i) {
            uint32_t r = idx[i];
            if (r >= tr) { if (oob) *oob = 1u; continue; }
            for (uint32_t c = 0; c < kc; ++c) {
                uint32_t g = c >> 5, p = c & 31u;
                size_t gi = (size_t)r * gpr + g;
                uint8_t b = pc[gi * 16u + (p >> 1)];
                uint32_t nib = (p & 1u) ? ((b >> 4) & 0x0fu) : (b & 0x0fu);
                int q = (nib & 8u) ? ((int)nib - 16) : (int)nib;
                out[(size_t)i * kc + c] = (float)q * m_f16_to_f32(sc[gi]);
            }
        }
        return 0;
    }
    if (strcmp(k, "tv_rocm_nf4_decode_f32") == 0) {
        const uint8_t *raw = ARG_PTR(const uint8_t *, 0);
        float *out = ARG_PTR(float *, 1);
        uint32_t ne = ARG_U32(2);
        for (uint32_t i = 0; i < ne; ++i) {
            const uint8_t *blk = raw + (size_t)(i >> 6) * 36u;
            float amax = 0.0f; memcpy(&amax, blk, 4);
            uint8_t b = blk[4u + ((i & 63u) >> 1)];
            uint32_t nib = (i & 1u) ? ((b >> 4) & 0x0fu) : (b & 0x0fu);
            out[i] = g_nf4_lut[nib] * amax;
        }
        return 0;
    }
    if (strcmp(k, "tv_rocm_nf4_gemv_f32") == 0 || strcmp(k, "tv_rocm_nf4_gemm_f32") == 0) {
        int is_gemm = (strcmp(k, "tv_rocm_nf4_gemm_f32") == 0);
        const float *x = ARG_PTR(const float *, is_gemm ? 0 : 1), *bias = ARG_PTR(const float *, 2);
        const uint8_t *wb = ARG_PTR(const uint8_t *, is_gemm ? 1 : 0);
        float *y = ARG_PTR(float *, 3);
        uint32_t bm = is_gemm ? ARG_U32(4) : 1u, nr = ARG_U32(is_gemm ? 5 : 4);
        uint32_t kc = ARG_U32(is_gemm ? 6 : 5), bpr = ARG_U32(is_gemm ? 7 : 6), hb = ARG_U32(is_gemm ? 8 : 7);
        for (uint32_t m = 0; m < bm; ++m) {
            const float *xr = x + (size_t)m * kc;
            for (uint32_t r = 0; r < nr; ++r) {
                double acc = 0.0;
                for (uint32_t b = 0; b < bpr; ++b) {
                    const uint8_t *blk = wb + ((size_t)r * bpr + b) * 36u;
                    float amax = 0.0f; memcpy(&amax, blk, 4);
                    double bs = 0.0;
                    for (uint32_t j = 0; j < 32u; ++j) {
                        uint8_t by = blk[4u + j];
                        bs += (double)g_nf4_lut[by & 0x0fu] * (double)xr[b * 64u + 2u * j]
                            + (double)g_nf4_lut[(by >> 4) & 0x0fu] * (double)xr[b * 64u + 2u * j + 1u];
                    }
                    acc += bs * (double)amax;
                }
                if (hb && bias) acc += (double)bias[r];
                y[(size_t)m * nr + r] = (float)acc;
            }
        }
        return 0;
    }
    if (strcmp(k, "tv_rocm_nf4_dq_lookup_f32") == 0) {
        const uint8_t *pn = ARG_PTR(const uint8_t *, 0);
        const float *es = ARG_PTR(const float *, 1);
        float *out = ARG_PTR(float *, 2);
        uint32_t ne = ARG_U32(3), bs = ARG_U32(4);
        for (uint32_t i = 0; i < ne; ++i) {
            uint8_t b = pn[i >> 1];
            uint32_t nib = (i & 1u) ? ((b >> 4) & 0x0fu) : (b & 0x0fu);
            out[i] = g_nf4_lut[nib] * es[i / bs];
        }
        return 0;
    }
    if (strcmp(k, "tv_rocm_nf4_dq_gemv_f32") == 0 || strcmp(k, "tv_rocm_nf4_dq_gemm_f32") == 0) {
        int is_gemm = (strcmp(k, "tv_rocm_nf4_dq_gemm_f32") == 0);
        const float *x = ARG_PTR(const float *, is_gemm ? 0 : 2), *es = ARG_PTR(const float *, is_gemm ? 2 : 1);
        const uint8_t *pn = ARG_PTR(const uint8_t *, is_gemm ? 1 : 0);
        const float *bias = ARG_PTR(const float *, 3);
        float *y = ARG_PTR(float *, 4);
        uint32_t bm = is_gemm ? ARG_U32(5) : 1u, nr = ARG_U32(is_gemm ? 6 : 5);
        uint32_t kc = ARG_U32(is_gemm ? 7 : 6), bs = ARG_U32(is_gemm ? 8 : 7), hb = ARG_U32(is_gemm ? 9 : 8);
        for (uint32_t m = 0; m < bm; ++m) {
            const float *xr = x + (size_t)m * kc;
            for (uint32_t r = 0; r < nr; ++r) {
                double acc = 0.0;
                size_t rb = (size_t)r * kc;
                for (uint32_t c = 0; c < kc; ++c) {
                    size_t idx = rb + c;
                    uint8_t b = pn[idx >> 1];
                    uint32_t nib = (idx & 1u) ? ((b >> 4) & 0x0fu) : (b & 0x0fu);
                    acc += (double)(g_nf4_lut[nib] * es[idx / bs]) * (double)xr[c];
                }
                if (hb && bias) acc += (double)bias[r];
                y[(size_t)m * nr + r] = (float)acc;
            }
        }
        return 0;
    }
    /* --- Inkling-2 Causal Device Kernels --- */
    if (strcmp(k, "tv_ink2_embed_rmsnorm_f32") == 0) {
        const uint16_t *emb = ARG_PTR(const uint16_t *, 0);
        const float *en = ARG_PTR(const float *, 1);
        float *out = ARG_PTR(float *, 2), eps = ARG_F32(6);
        uint32_t tid = ARG_U32(3), vr = ARG_U32(4), h = ARG_U32(5);
        if (tid >= vr) tid = vr - 1u;
        const uint16_t *row = emb + (size_t)tid * h;
        double sq = 0.0;
        for (uint32_t c = 0; c < h; ++c) { double v = (double)m_bf16_to_f32(row[c]); sq += v * v; }
        float inv = (float)(1.0 / sqrt(sq / (double)h + (double)eps));
        for (uint32_t c = 0; c < h; ++c) out[c] = m_bf16_to_f32(row[c]) * inv * en[c];
        return 0;
    }
    if (strcmp(k, "tv_ink2_copy_or_add_f32") == 0) {
        const float *a = ARG_PTR(const float *, 0), *b = ARG_PTR(const float *, 1);
        float *o = ARG_PTR(float *, 2);
        uint32_t n = ARG_U32(3), md = ARG_U32(4);
        for (uint32_t i = 0; i < n; ++i) o[i] = (md == 0u) ? a[i] : (a[i] + b[i]);
        return 0;
    }
    if (strcmp(k, "tv_ink2_mix_depth_f32") == 0) {
        const float *bn = ARG_PTR(const float *, 0), *cur = ARG_PTR(const float *, 1), *q = ARG_PTR(const float *, 2);
        float *out = ARG_PTR(float *, 3);
        uint32_t nb = ARG_U32(4), nq = ARG_U32(5), h = ARG_U32(6);
        double sq = 0.0;
        for (uint32_t c = 0; c < h; ++c) sq += (double)cur[c] * (double)cur[c];
        float cinv = (float)(1.0 / sqrt(sq / (double)h + 1.0e-6)), isqh = 1.0f / sqrtf((float)h);
        if (nb > 64u) nb = 64u;
        float scs[65];
        for (uint32_t qi = 0; qi < nq; ++qi) {
            const float *qv = q + (size_t)qi * h;
            float mx = -1.0e30f, se = 0.0f;
            for (uint32_t b = 0; b <= nb; ++b) {
                double d = 0.0;
                if (b < nb) { for (uint32_t c = 0; c < h; ++c) d += (double)bn[(size_t)b * h + c] * (double)qv[c]; }
                else { for (uint32_t c = 0; c < h; ++c) d += (double)(cur[c] * cinv) * (double)qv[c]; }
                scs[b] = (float)d * isqh;
                if (scs[b] > mx) mx = scs[b];
            }
            for (uint32_t b = 0; b <= nb; ++b) { scs[b] = expf(scs[b] - mx); se += scs[b]; }
            float is = 1.0f / ((se > 1.0e-30f) ? se : 1.0e-30f), *dst = out + (size_t)qi * h;
            for (uint32_t c = 0; c < h; ++c) {
                float acc = scs[nb] * is * (cur[c] * cinv);
                for (uint32_t b = 0; b < nb; ++b) acc += (scs[b] * is) * bn[(size_t)b * h + c];
                dst[c] = acc;
            }
        }
        return 0;
    }
    if (strcmp(k, "tv_ink2_prepare_loop_gate_in_f32") == 0) {
        const float *cur = ARG_PTR(const float *, 0), *msg = ARG_PTR(const float *, 1);
        float *gi = ARG_PTR(float *, 2);
        uint32_t h = ARG_U32(3);
        double sc = 0.0, sm = 0.0;
        for (uint32_t c = 0; c < h; ++c) { sc += (double)cur[c] * cur[c]; sm += (double)msg[c] * msg[c]; }
        float ic = (float)(1.0 / sqrt(sc / h + 1.0e-6)), im = (float)(1.0 / sqrt(sm / h + 1.0e-6));
        for (uint32_t c = 0; c < h; ++c) { gi[c] = cur[c] * ic; gi[h + c] = msg[c] * im; }
        return 0;
    }
    if (strcmp(k, "tv_ink2_apply_loop_gate_f32") == 0) {
        const float *cur = ARG_PTR(const float *, 0), *msg = ARG_PTR(const float *, 1);
        const float *gn = ARG_PTR(const float *, 2), *fg = ARG_PTR(const float *, 3);
        float *out = ARG_PTR(float *, 4);
        uint32_t h = ARG_U32(5);
        for (uint32_t i = 0; i < h; ++i) { float c = cur[i]; out[i] = c - tanhf(fg[i]) * c + tanhf(gn[i]) * msg[i]; }
        return 0;
    }
    if (strcmp(k, "tv_ink2_short_conv_step_f32") == 0) {
        const float *cur = ARG_PTR(const float *, 0), *w = ARG_PTR(const float *, 1), *dt = ARG_PTR(const float *, 2);
        float *hist = ARG_PTR(float *, 3), *out = ARG_PTR(float *, 4);
        uint32_t ch = ARG_U32(5), nc = ARG_U32(6), hd = ARG_U32(7), hd_fl = ARG_U32(8);
        uint32_t hl = (nc > 1u) ? (nc - 1u) : 0u;
        float sc = 1.0f / sqrtf((hd_fl ? 2.0f : 1.0f) * (float)nc + 1.0f);
        for (uint32_t c = 0; c < ch; ++c) {
            float cv = cur[c], acc = 0.0f;
            for (uint32_t i = 0; i < hl; ++i) acc += hist[(size_t)c * hl + i] * w[(size_t)c * nc + i];
            acc += cv * w[(size_t)c * nc + hl];
            if (hd_fl && dt && hd > 0u) {
                size_t to = (size_t)(c / hd) * nc;
                acc += cv * dt[to];
                for (uint32_t lag = 1u; lag < nc; ++lag) acc += hist[(size_t)c * hl + (hl - lag)] * dt[to + lag];
            }
            for (uint32_t i = 0; i + 1u < hl; ++i) hist[(size_t)c * hl + i] = hist[(size_t)c * hl + i + 1u];
            if (hl > 0u) hist[(size_t)c * hl + hl - 1u] = cv;
            out[c] = (cv + acc) * sc;
        }
        return 0;
    }
    if (strcmp(k, "tv_ink2_qk_clip_vnorm_f32") == 0) {
        float *q = ARG_PTR(float *, 0), *kv = ARG_PTR(float *, 1), *vv = ARG_PTR(float *, 2), *rel = ARG_PTR(float *, 3);
        const float *qsc = ARG_PTR(const float *, 4), *rsc = ARG_PTR(const float *, 5);
        uint32_t nh = ARG_U32(6), nkv = ARG_U32(7), hd = ARG_U32(8), dr = ARG_U32(9), hr = ARG_U32(10), swa = ARG_U32(11);
        float qkc = ARG_F32(12), rc = ARG_F32(13), tau = ARG_F32(14), eps = ARG_F32(15);
        for (uint32_t h = 0; h < nh; ++h) {
            float *qs = q + (size_t)h * hd, sq = 0.0f;
            for (uint32_t d = 0; d < hd; ++d) { qs[d] *= qsc[(size_t)h * hd + d]; sq += qs[d] * qs[d]; }
            float nm = sqrtf(sq), f = (nm > qkc && qkc > 0.0f) ? (qkc / nm) : 1.0f;
            if (!swa) f *= tau;
            for (uint32_t d = 0; d < hd; ++d) qs[d] *= f;
            if (hr && rel && rsc && dr > 0u) {
                float *rs = rel + (size_t)h * dr, rsq = 0.0f;
                for (uint32_t d = 0; d < dr; ++d) { rs[d] *= rsc[(size_t)h * dr + d]; rsq += rs[d] * rs[d]; }
                float rnm = sqrtf(rsq), rf = (rnm > rc && rc > 0.0f) ? (rc / rnm) : 1.0f;
                if (!swa) rf *= tau;
                for (uint32_t d = 0; d < dr; ++d) rs[d] *= rf;
            }
        }
        for (uint32_t kh = 0; kh < nkv; ++kh) {
            float *ks = kv + (size_t)kh * hd, *vs = vv + (size_t)kh * hd, ksq = 0.0f, vsq = 0.0f;
            for (uint32_t d = 0; d < hd; ++d) { ksq += ks[d] * ks[d]; vsq += vs[d] * vs[d]; }
            float knm = sqrtf(ksq);
            if (knm > qkc && qkc > 0.0f) { float kf = qkc / knm; for (uint32_t d = 0; d < hd; ++d) ks[d] *= kf; }
            float vinv = 1.0f / sqrtf(vsq / (float)hd + eps);
            for (uint32_t d = 0; d < hd; ++d) vs[d] *= vinv;
        }
        return 0;
    }
    if (strcmp(k, "tv_ink2_append_kv_f32") == 0) {
        const float *kv = ARG_PTR(const float *, 0), *vv = ARG_PTR(const float *, 1);
        float *kc = ARG_PTR(float *, 2), *vc = ARG_PTR(float *, 3);
        uint32_t *pc = ARG_PTR(uint32_t *, 4), ws = ARG_U32(5), pos = ARG_U32(6), kvd = ARG_U32(7);
        memcpy(kc + (size_t)ws * kvd, kv, (size_t)kvd * sizeof(float));
        memcpy(vc + (size_t)ws * kvd, vv, (size_t)kvd * sizeof(float));
        pc[ws] = pos;
        return 0;
    }
    if (strcmp(k, "tv_ink2_causal_gqa_f32") == 0) {
        const float *q = ARG_PTR(const float *, 0), *kc = ARG_PTR(const float *, 1), *vc = ARG_PTR(const float *, 2);
        const uint32_t *pc = ARG_PTR(const uint32_t *, 3);
        const float *sk = ARG_PTR(const float *, 4), *rq = ARG_PTR(const float *, 5), *rb = ARG_PTR(const float *, 6);
        const float *gl = ARG_PTR(const float *, 7);
        float *out = ARG_PTR(float *, 8), qks = ARG_F32(18);
        uint32_t cl = ARG_U32(9), cp = ARG_U32(10), nh = ARG_U32(11), nkv = ARG_U32(12), hd = ARG_U32(13);
        uint32_t dr = ARG_U32(14), re = ARG_U32(15), hr = ARG_U32(16), hg = ARG_U32(17);
        uint32_t grp = (nh / nkv) ? (nh / nkv) : 1u, kvd = nkv * hd;
        for (uint32_t h = 0; h < nh; ++h) {
            uint32_t kh = (h / grp < nkv) ? (h / grp) : (nkv - 1u);
            for (uint32_t d = 0; d < hd; ++d) {
                float m = 0.0f, l = 1.0f, acc = 0.0f;
                for (uint32_t idx = 0; idx < cl; ++idx) {
                    size_t ko = (size_t)idx * kvd + (size_t)kh * hd;
                    float dot = 0.0f, rt = 0.0f;
                    for (uint32_t i = 0; i < hd; ++i) dot += q[(size_t)h * hd + i] * kc[ko + i];
                    uint32_t dist = (cp >= pc[idx]) ? (cp - pc[idx]) : 0u;
                    if (hr && rq && rb && dist < re) {
                        for (uint32_t r = 0; r < dr; ++r) rt += rq[(size_t)h * dr + r] * rb[(size_t)dist * dr + r];
                    }
                    float s = dot * qks + rt - sk[h], mn = (s > m) ? s : m;
                    float al = expf(m - mn), be = expf(s - mn);
                    l = l * al + be; acc = acc * al + be * vc[ko + d]; m = mn;
                }
                float val = acc / l;
                if (hg && gl) val *= 1.0f / (1.0f + expf(-gl[(size_t)h * hd + d]));
                out[(size_t)h * hd + d] = val;
            }
        }
        return 0;
    }
    if (strcmp(k, "tv_ink2_block_res_boundary_f32") == 0) {
        const float *sa = ARG_PTR(const float *, 0);
        float *ca = ARG_PTR(float *, 1), *bn = ARG_PTR(float *, 2);
        uint32_t sl = ARG_U32(3), push = ARG_U32(4), h = ARG_U32(5);
        if (push) {
            double sq = 0.0;
            for (uint32_t c = 0; c < h; ++c) sq += (double)sa[c] * (double)sa[c];
            float inv = (float)(1.0 / sqrt(sq / (double)h + 1.0e-6));
            for (uint32_t c = 0; c < h; ++c) bn[(size_t)sl * h + c] = sa[c] * inv;
        } else {
            for (uint32_t c = 0; c < h; ++c) ca[c] += sa[c];
        }
        return 0;
    }
    if (strcmp(k, "tv_ink2_router_topk_sigmoid_f32") == 0) {
        const float *rl = ARG_PTR(const float *, 0), *rb = ARG_PTR(const float *, 1);
        uint32_t *ids = ARG_PTR(uint32_t *, 2), ne = ARG_U32(4), tk = ARG_U32(5), usm = ARG_U32(7);
        float *wts = ARG_PTR(float *, 3), rs = ARG_F32(6);
        if (tk > ne) tk = ne;
        float sm_mx = -1.0e30f, sm_sm = 1.0f, ws = 0.0f;
        if (usm) {
            for (uint32_t i = 0; i < ne; ++i) if (rl[i] > sm_mx) sm_mx = rl[i];
            float a = 0.0f;
            for (uint32_t i = 0; i < ne; ++i) a += expf(rl[i] - sm_mx);
            sm_sm = (a > 1.0e-30f) ? a : 1.0e-30f;
        }
        for (uint32_t s = 0; s < tk; ++s) {
            uint32_t bi = 0u; float bs = -1.0e30f; int fnd = 0;
            for (uint32_t i = 0; i < ne; ++i) {
                int used = 0;
                for (uint32_t p = 0; p < s; ++p) if (ids[p] == i) { used = 1; break; }
                if (used) continue;
                float pr = usm ? (expf(rl[i] - sm_mx) / sm_sm) : (1.0f / (1.0f + expf(-rl[i])));
                float sc = pr + (rb ? rb[i] : 0.0f);
                if (!fnd || sc > bs) { bs = sc; bi = i; fnd = 1; }
            }
            float pw = usm ? (expf(rl[bi] - sm_mx) / sm_sm) : (1.0f / (1.0f + expf(-rl[bi])));
            ids[s] = bi; wts[s] = pw; ws += pw;
        }
        float dn = (ws + 1.0e-20f > 1.0e-20f) ? (ws + 1.0e-20f) : 1.0e-20f;
        for (uint32_t s = 0; s < tk; ++s) wts[s] = (wts[s] / dn) * rs;
        return 0;
    }
    if (strcmp(k, "tv_ink2_moe_g32_situ_w13") == 0) {
        const uint8_t *pw = ARG_PTR(const uint8_t *, 0);
        const uint16_t *sw = ARG_PTR(const uint16_t *, 1);
        const uint32_t *ids = ARG_PTR(const uint32_t *, 2);
        const float *x = ARG_PTR(const float *, 3);
        float *mid = ARG_PTR(float *, 4);
        uint32_t tk = ARG_U32(5), inter = ARG_U32(6), h = ARG_U32(7), tag = ARG_U32(10);
        uint64_t eb = ARG_U64(8), eg = ARG_U64(9);
        float beta = ARG_F32(11), ib = ARG_F32(12), lb = ARG_F32(13), ilb = ARG_F32(14);
        for (uint32_t sl = 0; sl < tk; ++sl) {
            const uint8_t *base = pw + (size_t)ids[sl] * (size_t)eb;
            const uint16_t *sb = sw + (size_t)ids[sl] * (size_t)eg;
            for (uint32_t j = 0; j < inter; ++j) {
                float gv = 0.0f, uv = 0.0f;
                size_t gb = (size_t)j * h, ub = (size_t)(inter + j) * h;
                for (uint32_t c = 0; c < h; ++c) {
                    size_t gi = gb + c, ui = ub + c;
                    float gc, uc;
                    if (tag == 1u) {
                        gc = (float)((gi & 1u) ? ((base[gi >> 1] >> 4) & 0xFu) : (base[gi >> 1] & 0xFu)) - 7.5f;
                        uc = (float)((ui & 1u) ? ((base[ui >> 1] >> 4) & 0xFu) : (base[ui >> 1] & 0xFu)) - 7.5f;
                    } else {
                        gc = (float)((base[gi >> 2] >> ((gi & 3u) * 2u)) & 3u) - 1.5f;
                        uc = (float)((base[ui >> 2] >> ((ui & 3u) * 2u)) & 3u) - 1.5f;
                    }
                    gv += gc * m_f16_to_f32(sb[gi >> 5]) * x[c];
                    uv += uc * m_f16_to_f32(sb[ui >> 5]) * x[c];
                }
                float ga = beta * tanhf(gv * ib) / (1.0f + expf(-gv));
                float ua = (lb > 0.0f) ? (lb * tanhf(uv * ilb)) : uv;
                mid[(size_t)sl * inter + j] = ga * ua;
            }
        }
        return 0;
    }
    if (strcmp(k, "tv_ink2_moe_g32_w2_accum") == 0) {
        const uint8_t *pw = ARG_PTR(const uint8_t *, 0);
        const uint16_t *sw = ARG_PTR(const uint16_t *, 1);
        const uint32_t *ids = ARG_PTR(const uint32_t *, 2);
        const float *wts = ARG_PTR(const float *, 3), *mid = ARG_PTR(const float *, 4);
        float *out = ARG_PTR(float *, 5);
        uint32_t tk = ARG_U32(6), h = ARG_U32(7), inter = ARG_U32(8), tag = ARG_U32(11);
        uint64_t eb = ARG_U64(9), eg = ARG_U64(10);
        for (uint32_t r = 0; r < h; ++r) {
            float tot = 0.0f;
            for (uint32_t sl = 0; sl < tk; ++sl) {
                const uint8_t *base = pw + (size_t)ids[sl] * (size_t)eb;
                const uint16_t *sb = sw + (size_t)ids[sl] * (size_t)eg;
                const float *ms = mid + (size_t)sl * inter;
                float acc = 0.0f;
                for (uint32_t c = 0; c < inter; ++c) {
                    size_t wi = (size_t)r * inter + c;
                    float wc = (tag == 1u)
                        ? ((float)((wi & 1u) ? ((base[wi >> 1] >> 4) & 0xFu) : (base[wi >> 1] & 0xFu)) - 7.5f)
                        : ((float)((base[wi >> 2] >> ((wi & 3u) * 2u)) & 3u) - 1.5f);
                    acc += wc * m_f16_to_f32(sb[wi >> 5]) * ms[c];
                }
                tot += wts[sl] * acc;
            }
            out[r] = tot;
        }
        return 0;
    }
    if (strcmp(k, "tv_ink2_logits_epilogue_f32") == 0) {
        float *lg = ARG_PTR(float *, 0), sc = ARG_F32(3);
        uint32_t vs = ARG_U32(1), uvs = ARG_U32(2);
        for (uint32_t i = 0; i < vs; ++i) {
            if (i >= uvs) lg[i] = -INFINITY;
            else if (sc > 0.0f) lg[i] = sc * tanhf(lg[i] / sc);
        }
        return 0;
    }
    return MOCK_HIP_ERROR_LAUNCH_FAILURE;
}

int hipModuleLaunchKernel(
    void *f, unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int shmem, void *stream, void **kernelParams, void **extra
) {
    (void)shmem; (void)extra;
    int inj = check_injected_fault("hipModuleLaunchKernel");
    if (inj != 0) return inj;
    if (!f || !gx || !gy || !gz || !bx || !by || !bz) return MOCK_HIP_ERROR_INVALID_VALUE;
    MockFuncNode *fn = (MockFuncNode *)f;
    if (fn->tag != MOCK_HANDLE_FUNC) return MOCK_HIP_ERROR_INVALID_HANDLE;
    if (stream && ((MockObj *)stream)->tag != MOCK_HANDLE_STREAM) return MOCK_HIP_ERROR_INVALID_HANDLE;
    int rc = dispatch_mock_kernel(fn->name, kernelParams);
    if (rc == 0) { pthread_mutex_lock(&g_mu); g_kernel_launches += 1; pthread_mutex_unlock(&g_mu); }
    return rc;
}
