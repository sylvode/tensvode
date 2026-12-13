/* C11 hermetic mock of `libhccl.so` implementing genuine Huawei Ascend HCCL C ABI symbols:
 * `HcclGetRootInfo`, `HcclCommInitRootInfo`, `HcclCommDestroy`, `HcclAllReduce`,
 * `HcclAllGather`, `HcclReduceScatter`, and `HcclBroadcast`. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    MOCK_HCCL_SUCCESS = 0,
    MOCK_HCCL_ERR = 1,
    MOCK_HCCL_ROOT_INFO_BYTES = 4108,
    MOCK_HCCL_DT_FP32 = 4,
    MOCK_HCCL_DT_UINT32 = 9,
    MOCK_HCCL_DT_FP64 = 10,
    MOCK_HCCL_OP_SUM = 0,
    MOCK_HCCL_OP_MIN = 3,
    MOCK_MAX_RANKS = 16
};

typedef struct { char internal[MOCK_HCCL_ROOT_INFO_BYTES]; } HcclRootInfo;
typedef struct { uint32_t rank, world_size, group_id; } MockHcclComm;
typedef struct {
    void *send_buf;
    void *recv_buf;
    uint64_t count;
    int data_type;
    int op;
    uint32_t root;
    MockHcclComm *comm;
} PendingOp;

static uint32_t g_next_group_id = 1;
static uint32_t g_pending_count = 0;
static PendingOp g_pending[MOCK_MAX_RANKS];

static size_t dtype_bytes(int dt) { return (dt == MOCK_HCCL_DT_FP64) ? 8U : 4U; }

static int push_pending(void *s, void *r, uint64_t cnt, int dt, int op, uint32_t root, MockHcclComm *c) {
    if (g_pending_count >= MOCK_MAX_RANKS) return MOCK_HCCL_ERR;
    g_pending[g_pending_count++] = (PendingOp){ s, r, cnt, dt, op, root, c };
    return MOCK_HCCL_SUCCESS;
}

int HcclGetRootInfo(HcclRootInfo *root_info) {
    if (!root_info) return MOCK_HCCL_ERR;
    memset(root_info->internal, 0, sizeof(root_info->internal));
    uint32_t gid = g_next_group_id++;
    memcpy(root_info->internal, &gid, sizeof(gid));
    return MOCK_HCCL_SUCCESS;
}

int HcclCommInitRootInfo(uint32_t n_ranks, const HcclRootInfo *root_info, uint32_t rank, void **comm) {
    if (!root_info || !comm || n_ranks == 0 || n_ranks > MOCK_MAX_RANKS || rank >= n_ranks) {
        return MOCK_HCCL_ERR;
    }
    uint32_t gid = 0;
    memcpy(&gid, root_info->internal, sizeof(gid));
    MockHcclComm *c = (MockHcclComm *)calloc(1, sizeof(MockHcclComm));
    if (!c) return MOCK_HCCL_ERR;
    c->rank = rank;
    c->world_size = n_ranks;
    c->group_id = gid;
    *comm = (void *)c;
    return MOCK_HCCL_SUCCESS;
}

int HcclCommDestroy(void *comm) {
    if (comm) free(comm);
    return MOCK_HCCL_SUCCESS;
}

int HcclAllReduce(void *send_buf, void *recv_buf, uint64_t count, int dt, int op, void *comm, void *stream) {
    (void)stream;
    MockHcclComm *c = (MockHcclComm *)comm;
    if (!c || !send_buf || !recv_buf) return MOCK_HCCL_ERR;
    if (c->world_size == 1) {
        memcpy(recv_buf, send_buf, (size_t)count * dtype_bytes(dt));
        return MOCK_HCCL_SUCCESS;
    }
    if (push_pending(send_buf, recv_buf, count, dt, op, 0, c) != MOCK_HCCL_SUCCESS) return MOCK_HCCL_ERR;
    if (g_pending_count < c->world_size) return MOCK_HCCL_SUCCESS;
    if (dt == MOCK_HCCL_DT_FP32 && op == MOCK_HCCL_OP_SUM) {
        for (uint64_t j = 0; j < count; ++j) {
            float acc = 0.0f;
            for (uint32_t r = 0; r < g_pending_count; ++r) acc += ((const float *)g_pending[r].send_buf)[j];
            for (uint32_t r = 0; r < g_pending_count; ++r) ((float *)g_pending[r].recv_buf)[j] = acc;
        }
    } else if (dt == MOCK_HCCL_DT_UINT32 && op == MOCK_HCCL_OP_MIN) {
        for (uint64_t j = 0; j < count; ++j) {
            uint32_t mn = ((const uint32_t *)g_pending[0].send_buf)[j];
            for (uint32_t r = 1; r < g_pending_count; ++r) {
                uint32_t v = ((const uint32_t *)g_pending[r].send_buf)[j];
                if (v < mn) mn = v;
            }
            for (uint32_t r = 0; r < g_pending_count; ++r) ((uint32_t *)g_pending[r].recv_buf)[j] = mn;
        }
    }
    g_pending_count = 0;
    return MOCK_HCCL_SUCCESS;
}

int HcclAllGather(void *send_buf, void *recv_buf, uint64_t send_count, int dt, void *comm, void *stream) {
    (void)stream;
    MockHcclComm *c = (MockHcclComm *)comm;
    if (!c || !send_buf || !recv_buf) return MOCK_HCCL_ERR;
    size_t chunk_bytes = (size_t)send_count * dtype_bytes(dt);
    if (c->world_size == 1) {
        memcpy(recv_buf, send_buf, chunk_bytes);
        return MOCK_HCCL_SUCCESS;
    }
    if (push_pending(send_buf, recv_buf, send_count, dt, 0, 0, c) != MOCK_HCCL_SUCCESS) return MOCK_HCCL_ERR;
    if (g_pending_count < c->world_size) return MOCK_HCCL_SUCCESS;
    for (uint32_t d = 0; d < g_pending_count; ++d) {
        uint8_t *dst = (uint8_t *)g_pending[d].recv_buf;
        for (uint32_t s = 0; s < g_pending_count; ++s) {
            memcpy(dst + (size_t)g_pending[s].comm->rank * chunk_bytes, g_pending[s].send_buf, chunk_bytes);
        }
    }
    g_pending_count = 0;
    return MOCK_HCCL_SUCCESS;
}

int HcclReduceScatter(void *send_buf, void *recv_buf, uint64_t recv_count, int dt, int op, void *comm, void *stream) {
    (void)stream;
    MockHcclComm *c = (MockHcclComm *)comm;
    if (!c || !send_buf || !recv_buf) return MOCK_HCCL_ERR;
    if (c->world_size == 1) {
        memcpy(recv_buf, send_buf, (size_t)recv_count * dtype_bytes(dt));
        return MOCK_HCCL_SUCCESS;
    }
    if (push_pending(send_buf, recv_buf, recv_count, dt, op, 0, c) != MOCK_HCCL_SUCCESS) return MOCK_HCCL_ERR;
    if (g_pending_count < c->world_size) return MOCK_HCCL_SUCCESS;
    if (dt == MOCK_HCCL_DT_FP32 && op == MOCK_HCCL_OP_SUM) {
        for (uint32_t d = 0; d < g_pending_count; ++d) {
            uint64_t base = (uint64_t)g_pending[d].comm->rank * recv_count;
            float *dst = (float *)g_pending[d].recv_buf;
            for (uint64_t j = 0; j < recv_count; ++j) {
                float acc = 0.0f;
                for (uint32_t s = 0; s < g_pending_count; ++s) acc += ((const float *)g_pending[s].send_buf)[base + j];
                dst[j] = acc;
            }
        }
    }
    g_pending_count = 0;
    return MOCK_HCCL_SUCCESS;
}

int HcclBroadcast(void *buf, uint64_t count, int dt, uint32_t root, void *comm, void *stream) {
    (void)stream;
    MockHcclComm *c = (MockHcclComm *)comm;
    if (!c || !buf || root >= c->world_size) return MOCK_HCCL_ERR;
    if (c->world_size == 1) return MOCK_HCCL_SUCCESS;
    if (push_pending(buf, buf, count, dt, 0, root, c) != MOCK_HCCL_SUCCESS) return MOCK_HCCL_ERR;
    if (g_pending_count < c->world_size) return MOCK_HCCL_SUCCESS;
    const void *root_buf = NULL;
    for (uint32_t i = 0; i < g_pending_count; ++i) {
        if (g_pending[i].comm->rank == root) {
            root_buf = g_pending[i].send_buf;
            break;
        }
    }
    if (root_buf) {
        size_t nbytes = (size_t)count * dtype_bytes(dt);
        for (uint32_t i = 0; i < g_pending_count; ++i) {
            if (g_pending[i].recv_buf != root_buf) memcpy(g_pending[i].recv_buf, root_buf, nbytes);
        }
    }
    g_pending_count = 0;
    return MOCK_HCCL_SUCCESS;
}
