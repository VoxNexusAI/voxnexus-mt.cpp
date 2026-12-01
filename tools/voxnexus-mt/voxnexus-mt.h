#ifndef VOXNEXUS_MT_H
#define VOXNEXUS_MT_H

// Machine translation with encoder-decoder GGUF models (T5Gemma 2 architecture, e.g. 0.6B translation models).
//
// Usage: load a model once with voxnexus_mt_init(), call voxnexus_mt_translate() for every text, then
// voxnexus_mt_free(). See tools/voxnexus-mt/README.md for the model requirements and an example.
//
// Strings: every char * parameter and result is NUL-terminated UTF-8.
// Ownership: a result is owned by the caller and released with voxnexus_mt_result_free().
// Errors: functions return a status code, voxnexus_mt_last_error() describes the last failure of the calling thread.
// Threads: one context can be used from any thread, calls on the same context are serialized internally.
//          Create one context per thread to translate in parallel; the weights are memory-mapped and shared.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define VOXNEXUS_MT_VERSION "0.1.1"

#ifdef VOXNEXUS_MT_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef VOXNEXUS_MT_BUILD
#            define VOXNEXUS_MT_API __declspec(dllexport)
#        else
#            define VOXNEXUS_MT_API __declspec(dllimport)
#        endif
#    else
#        define VOXNEXUS_MT_API __attribute__ ((visibility ("default")))
#    endif
#else
#    define VOXNEXUS_MT_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct voxnexus_mt_context voxnexus_mt_context;

enum voxnexus_mt_status {
    VOXNEXUS_MT_OK                      = 0,
    VOXNEXUS_MT_ERROR_INVALID_ARGUMENT  = 1, // NULL pointer, empty text, invalid parameter
    VOXNEXUS_MT_ERROR_MODEL_LOAD        = 2, // file missing, unreadable or not a valid GGUF, or no CPU backend found
    VOXNEXUS_MT_ERROR_MODEL_UNSUPPORTED = 3, // valid GGUF, but not a compatible translation model
    VOXNEXUS_MT_ERROR_LANGUAGE          = 4, // unknown language or not supported by the model
    VOXNEXUS_MT_ERROR_INPUT_TOO_LONG    = 5, // the text needs more tokens than the encoder accepts
    VOXNEXUS_MT_ERROR_INFERENCE         = 6, // backend failure (e.g. out of memory)
    VOXNEXUS_MT_ERROR_CANCELLED         = 7, // stopped by voxnexus_mt_cancel() or the progress callback
};

enum voxnexus_mt_log_level {
    VOXNEXUS_MT_LOG_NONE  = 0,
    VOXNEXUS_MT_LOG_ERROR = 1,
    VOXNEXUS_MT_LOG_WARN  = 2,
    VOXNEXUS_MT_LOG_INFO  = 3,
    VOXNEXUS_MT_LOG_DEBUG = 4,
};

struct voxnexus_mt_params {
    int32_t n_threads;          // threads for decoding (one token at a time), <= 0: automatic, see README
    int32_t n_threads_batch;    // threads for the encoder (whole input at once), <= 0: automatic, see README
    int32_t n_gpu_layers;       // layers to offload to a GPU backend, 0: CPU only, -1: all
    int32_t max_input_tokens;   // encoder capacity incl. 4 control tokens, default 512
    int32_t max_output_tokens;  // generation limit, default 512
    float   repetition_penalty; // applied once to every generated token id, 1.0: off, default 1.05
    bool    use_mmap;           // memory-map the model file, default true
    int32_t poll;               // 0-100: how long idle CPU worker threads spin before they sleep, default 0 (sleep, saves power)
};

struct voxnexus_mt_result {
    char *  text;             // translation, owned by the result
    int32_t n_input_tokens;   // encoder tokens, incl. control tokens
    int32_t n_output_tokens;  // generated tokens, excl. end of sequence
    bool    truncated;        // generation stopped at max_output_tokens
    double  t_encode_ms;      // tokenization and encoder
    double  t_first_token_ms; // from the call until the first output token
    double  t_decode_ms;      // all decoder steps
    double  t_total_ms;       // whole call
};

VOXNEXUS_MT_API struct voxnexus_mt_params voxnexus_mt_default_params(void);

// params can be NULL for the defaults, *ctx is set on success only
VOXNEXUS_MT_API enum voxnexus_mt_status voxnexus_mt_init(
        const char                      * model_path,
        const struct voxnexus_mt_params * params,
        voxnexus_mt_context             ** ctx);

VOXNEXUS_MT_API void voxnexus_mt_free(voxnexus_mt_context * ctx);

// source and target are language codes, e.g. "zh", "en", "ja" (see voxnexus_mt_language_code)
// out is cleared first, its text is NULL unless the call succeeds
VOXNEXUS_MT_API enum voxnexus_mt_status voxnexus_mt_translate(
        voxnexus_mt_context       * ctx,
        const char                * text,
        const char                * source,
        const char                * target,
        struct voxnexus_mt_result * out);

// called with the translation so far (complete UTF-8 characters) whenever it grows, on the calling thread
// return false to stop the call, which then returns VOXNEXUS_MT_ERROR_CANCELLED
typedef bool (*voxnexus_mt_progress_callback)(const char * text, void * user_data);

// like voxnexus_mt_translate, reporting the partial translation to callback
VOXNEXUS_MT_API enum voxnexus_mt_status voxnexus_mt_translate_stream(
        voxnexus_mt_context           * ctx,
        const char                    * text,
        const char                    * source,
        const char                    * target,
        voxnexus_mt_progress_callback   callback,
        void                          * user_data,
        struct voxnexus_mt_result     * out);

// makes the call running on ctx return VOXNEXUS_MT_ERROR_CANCELLED soon, can be called from any thread
// it has no effect on calls that start later
VOXNEXUS_MT_API void voxnexus_mt_cancel(voxnexus_mt_context * ctx);

VOXNEXUS_MT_API void voxnexus_mt_result_free(struct voxnexus_mt_result * res);

// languages of the loaded model, the strings stay valid until voxnexus_mt_free
VOXNEXUS_MT_API int32_t      voxnexus_mt_n_languages      (const voxnexus_mt_context * ctx);
VOXNEXUS_MT_API const char * voxnexus_mt_language_code    (const voxnexus_mt_context * ctx, int32_t i); // e.g. "zh-Hans"
VOXNEXUS_MT_API const char * voxnexus_mt_language_model_code(const voxnexus_mt_context * ctx, int32_t i); // e.g. "zho_Hans"

// message of the last failed call on this thread, never NULL
VOXNEXUS_MT_API const char * voxnexus_mt_last_error(void);

VOXNEXUS_MT_API const char * voxnexus_mt_status_str(enum voxnexus_mt_status status);

// VOXNEXUS_MT_VERSION of the library that is linked, e.g. "0.1.0"
VOXNEXUS_MT_API const char * voxnexus_mt_version(void);

// process-wide, also applies to the llama.cpp and ggml logs, default: VOXNEXUS_MT_LOG_ERROR
VOXNEXUS_MT_API void voxnexus_mt_set_log_level(enum voxnexus_mt_log_level level);

#ifdef __cplusplus
}
#endif

#endif // VOXNEXUS_MT_H
