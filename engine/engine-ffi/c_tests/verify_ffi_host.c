/* C11 Host Verification Binary (compiled against Release libtensvode_engine_ffi.so).
 * Verifies:
 * 1. Callback-reentrant non-blocking `tv_handle_close(h)` inside token callback (no deadlock!),
 *    AND `tv_handle_drain(h)` inside callback returns `TV_ERR_WOULD_DEADLOCK`.
 * 2. Generational ABA protection: stale handle rejected with `TV_ERR_INVALID_HANDLE` after slot reuse.
 * 3. `catch_unwind` panic quarantine: `tv_inject_panic_for_test(h_bad)` returns `TV_ERR_POISONED`
 *    without crashing C host, poisons ONLY `h_bad`, leaves sibling `h_good` working, and closes cleanly.
 * 4. Async background worker `tv_engine_generate_async` + `tv_handle_drain` `userdata` free safety
 *    + `tv_global_shutdown_join` `dlclose` thread join barrier.
 */
#include "../include/tensvode_ffi.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>
#include <sched.h>

typedef struct {
    TvHandle self_handle;
    atomic_int callback_count;
    int drain_inside_cb_rc;
    int close_inside_cb_rc;
    uint64_t canary;
} StreamCtx;

static void reentrant_close_cb(const uint8_t* ptr, size_t len, void* userdata) {
    (void)ptr;
    (void)len;
    StreamCtx* ctx = (StreamCtx*)userdata;
    assert(ctx->canary == 0x5456CAFEBABE0016ULL);
    ctx->callback_count += 1;
    if (ctx->callback_count == 1) {
        /* Calling blocking drain inside own callback MUST fail fast with TV_ERR_WOULD_DEADLOCK! */
        ctx->drain_inside_cb_rc = tv_handle_drain(ctx->self_handle);
        /* Calling non-blocking close inside own callback MUST succeed immediately without deadlock! */
        ctx->close_inside_cb_rc = tv_handle_close(ctx->self_handle);
    }
}

static void async_count_cb(const uint8_t* ptr, size_t len, void* userdata) {
    (void)ptr;
    (void)len;
    StreamCtx* ctx = (StreamCtx*)userdata;
    assert(ctx->canary == 0x5456CAFEBABE0016ULL);
    ctx->callback_count += 1;
}

int main(void) {
    /* 1. Callback-reentrant close + would-deadlock guard */
    TvHandle h1 = TV_INVALID_HANDLE;
    assert(tv_engine_create_tier0(&h1) == TV_OK);
    assert(h1 != TV_INVALID_HANDLE);

    StreamCtx* ctx1 = (StreamCtx*)calloc(1, sizeof(StreamCtx));
    assert(ctx1 != NULL);
    ctx1->self_handle = h1;
    ctx1->canary = 0x5456CAFEBABE0016ULL;

    int32_t rc_gen = tv_engine_generate_stream(h1, "ALERT sshd Failed password", 8, reentrant_close_cb, ctx1);
    assert(rc_gen == TV_OK);
    assert(ctx1->callback_count >= 1);
    assert(ctx1->drain_inside_cb_rc == TV_ERR_WOULD_DEADLOCK);
    assert(ctx1->close_inside_cb_rc == TV_OK);

    /* Outside callback, drain returns TV_OK and guarantees ctx1 can be safely freed! */
    assert(tv_handle_drain(h1) == TV_OK);
    ctx1->canary = 0;
    free(ctx1);

    /* 2. Generational ABA protection: stale h1 MUST fail even after creating h2 in slot 0! */
    TvHandle h2 = TV_INVALID_HANDLE;
    assert(tv_engine_create_tier0(&h2) == TV_OK);
    assert(h2 != h1);
    uint32_t lbl = 0;
    float anom = 0.0f;
    assert(tv_engine_classify(h1, (const uint8_t*)"test", 4, &lbl, &anom) == TV_ERR_INVALID_HANDLE);
    assert(tv_engine_classify(h2, (const uint8_t*)"ALERT root login", 16, &lbl, &anom) == TV_OK);

    /* 3. catch_unwind panic isolation: poison h_bad while h2 stays healthy! */
    TvHandle h_bad = TV_INVALID_HANDLE;
    assert(tv_engine_create_tier0(&h_bad) == TV_OK);
    assert(tv_inject_panic_for_test(h_bad) == TV_ERR_POISONED);

    char err_buf[128];
    size_t err_len = tv_last_error_message(err_buf, sizeof(err_buf));
    assert(err_len > 0);
    /* Subsequent calls to poisoned handle return TV_ERR_POISONED, while h2 still succeeds! */
    assert(tv_engine_classify(h_bad, (const uint8_t*)"test", 4, &lbl, &anom) == TV_ERR_POISONED);
    assert(tv_engine_classify(h2, (const uint8_t*)"SELECT * FROM users", 19, &lbl, &anom) == TV_OK);
    assert(tv_handle_close(h_bad) == TV_OK);
    assert(tv_handle_drain(h_bad) == TV_OK);

    /* 4. Async worker stream + userdata drain + global dlclose shutdown barrier */
    StreamCtx* ctx_async = (StreamCtx*)calloc(1, sizeof(StreamCtx));
    assert(ctx_async != NULL);
    ctx_async->self_handle = h2;
    ctx_async->canary = 0x5456CAFEBABE0016ULL;

    assert(tv_engine_generate_async(h2, "GET /etc/passwd HTTP/1.1", 8, async_count_cb, ctx_async) == TV_OK);
    while (atomic_load(&ctx_async->callback_count) < 1) {
        sched_yield();
    }
    assert(tv_handle_close(h2) == TV_OK);
    assert(tv_handle_drain(h2) == TV_OK);
    assert(atomic_load(&ctx_async->callback_count) >= 1);
    ctx_async->canary = 0;
    free(ctx_async);

    assert(tv_global_shutdown_join() == TV_OK);
    printf("C_HOST_FFI_VERIFICATION_OK: reentrant_close + generational_aba + panic_poison + async_drain_shutdown\n");
    return 0;
}
