#ifndef TENSVODE_FFI_H
#define TENSVODE_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint64_t TvHandle;
#define TV_INVALID_HANDLE ((TvHandle)0ULL)

#define TV_OK                      0
#define TV_ERR_INVALID_HANDLE     -1
#define TV_ERR_NULL_PTR           -2
#define TV_ERR_RUNTIME            -3
#define TV_ERR_POISONED           -4
#define TV_ERR_WOULD_DEADLOCK     -5
#define TV_ERR_SHUTTING_DOWN      -6
#define TV_ERR_UNSUPPORTED_ABI    -7
#define TV_ERR_RESOURCE_EXHAUSTED -8

#define TV_SESSION_ABI_VERSION    1U

/* Model family identifiers returned by tv_model_probe / tv_session_get_metrics */
#define TV_MODEL_FAMILY_TIER0      0U
#define TV_MODEL_FAMILY_QWEN4EXP   1U
#define TV_MODEL_FAMILY_INKLING2   2U
#define TV_MODEL_FAMILY_DENSE_GGUF 3U
#define TV_MODEL_FAMILY_HF_DIR     4U
#define TV_MODEL_FAMILY_UNKNOWN    255U

/* Requested backend values */
#define TV_BACKEND_AUTO   0U
#define TV_BACKEND_CPU    1U
#define TV_BACKEND_METAL  2U
#define TV_BACKEND_VULKAN 3U

/* Effective backend identifiers */
#define TV_EFFECTIVE_METAL_FULL_RESIDENT    1U
#define TV_EFFECTIVE_METAL_HYBRID_STREAMING 2U
#define TV_EFFECTIVE_CPU_QUANT_STREAMING    3U
#define TV_EFFECTIVE_CPU_FULL_RESIDENT      4U

/* Memory residency modes */
#define TV_MEMORY_MODE_AUTO              0U
#define TV_MEMORY_MODE_FULL_RESIDENT     1U
#define TV_MEMORY_MODE_STREAMING_EXPERTS 2U

/* Lookahead Expert Scheduling modes */
#define TV_LES_MODE_OFF             0U
#define TV_LES_MODE_SHADOW_OBSERVE  1U
#define TV_LES_MODE_ACTIVE_ONE_LAYER 2U

/* Memory pressure severity levels */
#define TV_PRESSURE_NORMAL   0U
#define TV_PRESSURE_MODERATE 1U
#define TV_PRESSURE_LOW      2U
#define TV_PRESSURE_CRITICAL 3U

typedef void (*TvTokenCallback)(const uint8_t* utf8_ptr, size_t len, void* userdata);

typedef struct TvSessionConfig {
    uint32_t abi_version;
    uint32_t memory_mode;
    uint32_t requested_backend;
    uint32_t lookahead_mode;
    uint32_t enable_draft;
    uint32_t max_context_tokens;
    uint64_t app_budget_bytes;
    uint32_t expert_pool_slots;
    uint32_t _reserved;
    uint64_t expert_pool_bytes;
} TvSessionConfig;

typedef struct TvModelProbeInfo {
    uint32_t model_family;
    uint32_t shard_count;
    uint32_t vocab_size;
    uint32_t layer_count;
    uint32_t hidden_dim;
    uint32_t expert_count;
    uint32_t expert_used_count;
    uint32_t recommended_mode;
    uint32_t effective_backend;
    uint32_t can_run_in_budget;
    uint64_t total_tensor_bytes;
    uint64_t fixed_resident_bytes;
    uint64_t streamed_expert_bytes;
    uint64_t single_expert_bytes;
    char fallback_reason[128];
} TvModelProbeInfo;

typedef struct TvSessionMetrics {
    uint32_t model_family;
    uint32_t effective_backend;
    uint64_t resident_bytes;
    uint64_t streamed_bytes;
    uint64_t logical_reads;
    uint64_t physical_reads;
    uint64_t logical_bytes_read;
    uint64_t physical_bytes_read;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t prefetch_hits_on_time;
    uint64_t prefetch_hits_late;
    uint64_t prefetch_wasted_bytes;
    uint64_t temp_expert_allocs;
    uint64_t reclaim_events;
    uint64_t reclaim_bytes_freed;
    uint64_t peak_pool_bytes;
    char fallback_reason[128];
} TvSessionMetrics;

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

/* Versioned Mobile Session & Header-Only Model Probe ABI */
int32_t tv_model_probe(
    const char* path_cstr,
    uint32_t requested_backend,
    uint64_t app_budget_bytes,
    TvModelProbeInfo* out_info
);
int32_t tv_session_open(
    const char* path_cstr,
    const TvSessionConfig* config,
    TvHandle* out_handle
);
int32_t tv_session_generate_stream(
    TvHandle handle,
    const char* prompt_cstr,
    size_t max_new_tokens,
    TvTokenCallback callback,
    void* userdata
);
int32_t tv_session_cancel(TvHandle handle);
int32_t tv_session_notify_memory_pressure(
    TvHandle handle,
    uint32_t pressure_level,
    uint64_t* out_reclaimed_bytes
);
int32_t tv_session_get_metrics(TvHandle handle, TvSessionMetrics* out_metrics);

/* Real-Time Full-Duplex Incremental Streaming ABI (Spec §8) */
TvHandle tv_session_open_realtime(uint8_t enable_audio, uint8_t enable_video);
int32_t tv_session_append_tokens(
    TvHandle handle,
    const uint32_t* token_ids,
    size_t len,
    size_t* out_context_tokens
);
int32_t tv_session_append_audio(
    TvHandle handle,
    const float* pcm_f32,
    size_t sample_count,
    uint32_t sample_rate,
    uint64_t pts_us
);
int32_t tv_session_append_video_frame(
    TvHandle handle,
    const uint8_t* rgb_bytes,
    size_t byte_len,
    uint32_t width,
    uint32_t height,
    uint32_t frame_seq,
    uint8_t is_keyframe,
    uint64_t pts_us
);
int32_t tv_session_interrupt_truncate(
    TvHandle handle,
    size_t target_token_pos,
    size_t* out_new_pos
);

#ifdef __cplusplus
}
#endif

#endif /* TENSVODE_FFI_H */
