/* C11 hermetic mock of `libnccl.so.2` implementing `ncclCommInitAll`, `ncclGroupStart`/`ncclGroupEnd`
 * multi-rank collective queuing, and immediate single-rank execution across the genuine NCCL 2.x C ABI. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int rank;
    int world_size;
    int group_id;
} MockNcclComm;

enum {
    MOCK_NCCL_SUCCESS = 0,
    MOCK_MAX_PENDING = 16
};

typedef struct {
    const void *sendbuff;
    void *recvbuff;
    size_t count;
    int datatype;
    int op;
    MockNcclComm *comm;
} PendingAllReduce;

static int g_in_group = 0;
static int g_pending_count = 0;
static PendingAllReduce g_pending[MOCK_MAX_PENDING];

int ncclGetVersion(int *version) {
    if (!version) return 1;
    *version = 22803; /* NCCL 2.28.3 */
    return MOCK_NCCL_SUCCESS;
}

int ncclCommInitAll(size_t *comms, int ndev, const int *devlist) {
    (void)devlist;
    if (!comms || ndev <= 0 || ndev > MOCK_MAX_PENDING) return 1;
    static int next_gid = 1;
    int gid = next_gid++;
    for (int i = 0; i < ndev; ++i) {
        MockNcclComm *c = (MockNcclComm *)calloc(1, sizeof(MockNcclComm));
        if (!c) return 2;
        c->rank = i;
        c->world_size = ndev;
        c->group_id = gid;
        comms[i] = (size_t)(uintptr_t)c;
    }
    return MOCK_NCCL_SUCCESS;
}

int ncclCommDestroy(size_t comm) {
    if (comm != 0) {
        free((void *)(uintptr_t)comm);
    }
    return MOCK_NCCL_SUCCESS;
}

int ncclGroupStart(void) {
    g_in_group = 1;
    g_pending_count = 0;
    return MOCK_NCCL_SUCCESS;
}

int ncclGroupEnd(void) {
    if (!g_in_group) return 1;
    g_in_group = 0;
    if (g_pending_count > 0 && g_pending[0].datatype == 7 /* FLOAT32 */) {
        size_t n = g_pending[0].count;
        for (size_t j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (int r = 0; r < g_pending_count; ++r) {
                const float *src = (const float *)g_pending[r].sendbuff;
                acc += src[j];
            }
            for (int r = 0; r < g_pending_count; ++r) {
                float *dst = (float *)g_pending[r].recvbuff;
                dst[j] = acc;
            }
        }
    }
    g_pending_count = 0;
    return MOCK_NCCL_SUCCESS;
}

int ncclAllReduce(
    const void *sendbuff,
    void *recvbuff,
    size_t count,
    int datatype,
    int op,
    size_t comm,
    size_t stream
) {
    (void)stream;
    MockNcclComm *c = (MockNcclComm *)(uintptr_t)comm;
    if (!c || !sendbuff || !recvbuff) return 1;
    if (g_in_group) {
        if (g_pending_count >= MOCK_MAX_PENDING) return 2;
        g_pending[g_pending_count++] = (PendingAllReduce){
            .sendbuff = sendbuff,
            .recvbuff = recvbuff,
            .count = count,
            .datatype = datatype,
            .op = op,
            .comm = c
        };
        return MOCK_NCCL_SUCCESS;
    }
    if (c->world_size == 1) {
        size_t elem_bytes = (datatype == 8) ? 8 : 4;
        memcpy(recvbuff, sendbuff, count * elem_bytes);
        return MOCK_NCCL_SUCCESS;
    }
    return 1;
}

int ncclAllGather(
    const void *sendbuff,
    void *recvbuff,
    size_t sendcount,
    int datatype,
    size_t comm,
    size_t stream
) {
    (void)stream;
    MockNcclComm *c = (MockNcclComm *)(uintptr_t)comm;
    if (!c || !sendbuff || !recvbuff || c->world_size != 1) return 1;
    size_t elem_bytes = (datatype == 8) ? 8 : 4;
    memcpy(recvbuff, sendbuff, sendcount * elem_bytes);
    return MOCK_NCCL_SUCCESS;
}

int ncclReduceScatter(
    const void *sendbuff,
    void *recvbuff,
    size_t recvcount,
    int datatype,
    int op,
    size_t comm,
    size_t stream
) {
    (void)op;
    (void)stream;
    MockNcclComm *c = (MockNcclComm *)(uintptr_t)comm;
    if (!c || !sendbuff || !recvbuff || c->world_size != 1) return 1;
    size_t elem_bytes = (datatype == 8) ? 8 : 4;
    memcpy(recvbuff, sendbuff, recvcount * elem_bytes);
    return MOCK_NCCL_SUCCESS;
}
