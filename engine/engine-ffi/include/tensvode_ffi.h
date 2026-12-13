#ifndef TENSVODE_FFI_H
#define TENSVODE_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint64_t TvHandle;
#define TV_INVALID_HANDLE ((TvHandle)0ULL)

#define TV_OK                  0
#define TV_ERR_INVALID_HANDLE -1
#define TV_ERR_NULL_PTR       -2
#define TV_ERR_RUNTIME        -3
#define TV_ERR_POISONED       -4
#define TV_ERR_WOULD_DEADLOCK -5
#define TV_ERR_SHUTTING_DOWN  -6

typedef void (*TvTokenCallback)(const uint8_t* utf8_ptr, size_t len, void* userdata);

size_t tv_last_error_message(char* out_buf, size_t buf_cap);
int32_t tv_engine_create_tier0(TvHandle* out_handle);
int32_t tv_engine_generate_stream(
    TvHandle handle,
    const char* prompt_cstr,
    size_t max_new_tokens,
    TvTokenCallback callback,
    void* userdata
);
int32_t tv_engine_generate_async(
    TvHandle handle,
    const char* prompt_cstr,
    size_t max_new_tokens,
    TvTokenCallback callback,
    void* userdata
);
int32_t tv_engine_classify(
    TvHandle handle,
    const uint8_t* payload_ptr,
    size_t payload_len,
    uint32_t* out_label,
    float* out_anomaly_score
);
int32_t tv_inject_panic_for_test(TvHandle handle);
int32_t tv_handle_close(TvHandle handle);
int32_t tv_handle_drain(TvHandle handle);
int32_t tv_global_shutdown_join(void);

#ifdef __cplusplus
}
#endif

#endif /* TENSVODE_FFI_H */
