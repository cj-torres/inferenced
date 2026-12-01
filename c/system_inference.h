#ifndef SYSTEM_INFERENCE_H
#define SYSTEM_INFERENCE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define SI_ABI_VERSION 1
#define SI_DEFAULT_SOCKET "/run/system-inference/inference.sock"
typedef struct si_client si_client;
typedef struct si_model si_model;
typedef struct { char code[65]; char message[513]; int retryable; uint32_t retry_after_ms; } si_error;
typedef struct {
    float *vectors;                 /* owned contiguous row-major [rows][dimension] */
    size_t rows, dimension;
    char profile_id[257], bundle_id[257], execution_id[257];
    char server_instance_id[257], purpose[17], dtype[17], normalization[17];
    char *receipt_json;              /* owned entire validated response, UTF-8 */
} si_result;
/* Return 0 on success, -1 on failure; optional error output never echoes input.
 * Strings use explicit byte lengths except NUL-terminated IDs/socket path.
 * Input text must be strict UTF-8 without embedded NUL; no ownership transfer.
 * Client calls are serialized; si_cancel may run concurrently to cancel the
 * currently active call. A model object must not be used by simultaneous calls.
 * Separate model objects can share one serialized client. Do not call disconnect/model_free concurrently with
 * other calls. Model objects belong to their originating connection. All result
 * memory belongs to the caller until si_result_free; outputs are reset on error.
 * One monotonic deadline includes queued lock wait, send, reply and retries.
 * Up to two backoff retries are made only on server-declared retryable errors;
 * no automatic reconnect, implicit reacquire or retry after transport failure.
 * C ABI v1 negotiates wire v1, IEEE-754 float32 output and local Unix sockets.
 */
int si_connect(const char *socket_path, uint32_t timeout_ms, si_client **out, si_error *error);
int si_acquire(si_client *, const char *profile_id, const char *placement,
               const char *service_class, uint32_t timeout_ms, si_model **out, si_error *error);
/* Additional ABI-compatible broker entry points. Names resolve once to an
 * immutable authorized profile. NULL constraint fields use service defaults. */
int si_acquire_ex(si_client *, const char *name_or_profile, const char *placement,
                 const char *service_class, const char *device_kind,
                 const char *cpu_graph_fallback, uint32_t timeout_ms,
                 si_model **out, si_error *error);
typedef enum { SI_FLOAT32=1, SI_INT64=2 } si_dtype;
typedef struct {
    char name[129]; si_dtype dtype; size_t rank, shape[8], count; void *values;
} si_tensor;
typedef struct { si_tensor *tensors; size_t count; char *receipt_json; } si_tensor_result;
/* Dense row-major buffers; caller retains input ownership. int64 values are
 * restricted to +/- (2^53-1) by wire v1. Result buffers are owned until free. */
int si_run(si_model *, const si_tensor *, size_t count, uint32_t timeout_ms,
           si_tensor_result **out, si_error *error);
void si_tensor_result_free(si_tensor_result *);
int si_embed_utf8(si_model *, const char *purpose, const char *const *texts,
                  const size_t *byte_lengths, size_t count, uint32_t timeout_ms,
                  si_result **out, si_error *error);
/* Sends a cancellation request for this connection's active call. A successful
 * return means sent, NOT completed or resources reclaimed. The active call's
 * eventual reply determines its outcome. If idle, returns success immediately. */
int si_cancel(si_client *, uint32_t timeout_ms, si_error *error);
int si_renew(si_model *, uint32_t timeout_ms, si_error *error);
int si_release(si_model *, uint32_t timeout_ms, si_error *error);
void si_model_free(si_model *);       /* local free; release first, or disconnect */
void si_result_free(si_result *);
void si_disconnect(si_client *);     /* releases every connection-bound lease */
/* Protocol 2 uses a separate connection. si_v2_call returns an owned, strictly
 * validated complete response envelope. Free it with si_v2_json_free. Natural
 * request JSON contains text or uploaded blob handles; the daemon preprocesses
 * all modalities. Mutations require the protocol's idempotency_key field.
 * Pass the control socket explicitly for operator registration methods. */
int si_v2_connect(const char *socket_path, uint32_t timeout_ms, si_client **out, si_error *error);
int si_v2_call(si_client *, const char *method, const char *params_json,
               size_t params_bytes, uint32_t timeout_ms, char **response_json, si_error *error);
void si_v2_json_free(char *response_json);
/* Reads one bounded regular file, uploads in 128 KiB chunks, and commits it.
 * No tokenizer, image/audio decoder or model library runs in this client.
 * The returned caller-owned handle survives connections until released/expired.
 * Release with input.release after submitting a job that retains it. */
int si_v2_upload_path(si_client *, const char *path, const char *media_type_hint,
                      uint32_t timeout_ms, char blob_id[67], si_error *error);

/* Natural result ABI is separate from legacy si_result. All pointers are owned
 * until si_v2_result_free. expected_model_id is an immutable package identity;
 * a name must first be resolved using models.describe. */
typedef enum { SI_V2_EMBEDDING=1, SI_V2_SCORING=2, SI_V2_TRANSCRIPTION=3, SI_V2_GENERATION=4 } si_v2_task;
typedef struct { double start_seconds, end_seconds; char *text; } si_v2_segment;
typedef struct {
    si_v2_task task; float *values; size_t rows, dimension;
    char *text, *response_json; char model_id[72], execution_id[72], vector_space_id[72];
    char placement[8], finish_reason[16]; size_t input_tokens, output_tokens;
    si_v2_segment *segments; size_t segment_count;
} si_v2_result;
int si_v2_submit(si_client *, const char *request_json, size_t request_bytes,
                  uint32_t timeout_ms, char job_id[67], si_error *);
int si_v2_wait_result(si_client *, const char *job_id, const char *expected_model_id,
                       uint32_t timeout_ms, si_v2_result **out, si_error *);
int si_v2_job_cancel(si_client *, const char *job_id, uint32_t timeout_ms, si_error *);
void si_v2_result_free(si_v2_result *);

#ifdef __cplusplus
}
#endif
#endif
