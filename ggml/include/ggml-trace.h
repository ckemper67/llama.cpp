#pragma once

// timeline tracing of the host and the devices, for finding out where the time of a step goes
//
// off unless the environment variable GGML_TRACE names an output file ("%p" is replaced by the process id, for
// programs that start child processes). every span is one JSON object per line:
//
//   {"pid":1,"tid":1,"track":"cpu","name":"decode","tag":"mtp","t0":100,"t1":250,"n":4}
//
// t0 and t1 are in microseconds on the clock of ggml_time_us(), also for device spans. n is a size: tokens or nodes
//
// tools/kforge reads these files

#include "ggml.h"

#ifdef  __cplusplus
extern "C" {
#endif

GGML_API bool ggml_trace_enabled(void);

// track: "cpu", "gpu" or "count". track and name are copied, tag must be a string literal (or NULL)
GGML_API void ggml_trace_span(const char * track, const char * name, const char * tag, int64_t t_start_us, int64_t t_end_us, int64_t n);

// an amount without a duration, e.g. the number of generated tokens
GGML_API void ggml_trace_count(const char * name, int64_t n);

// process-wide label of the work that is being submitted, so that device spans can be assigned to a model or context
// returns the previous tag. must be a string literal (or NULL)
GGML_API const char * ggml_trace_set_tag(const char * tag);
GGML_API const char * ggml_trace_get_tag(void);

// spans are buffered and written in blocks and at exit
GGML_API void ggml_trace_flush(void);

#ifdef  __cplusplus
}

// records the lifetime of the object as a span of the "cpu" track. name must outlive the object
struct ggml_trace_scope {
    const char * name;
    int64_t      n;
    int64_t      t_start_us;

    explicit ggml_trace_scope(const char * name, int64_t n = 0) :
        name(name), n(n), t_start_us(ggml_trace_enabled() ? ggml_time_us() : -1) {}

    ~ggml_trace_scope() {
        if (t_start_us >= 0) {
            ggml_trace_span("cpu", name, ggml_trace_get_tag(), t_start_us, ggml_time_us(), n);
        }
    }

    ggml_trace_scope(const ggml_trace_scope &) = delete;
    ggml_trace_scope & operator=(const ggml_trace_scope &) = delete;
};

// sets the tag for the lifetime of the object
struct ggml_trace_tag_scope {
    const char * prev;

    explicit ggml_trace_tag_scope(const char * tag) : prev(ggml_trace_set_tag(tag)) {}
    ~ggml_trace_tag_scope() { ggml_trace_set_tag(prev); }

    ggml_trace_tag_scope(const ggml_trace_tag_scope &) = delete;
    ggml_trace_tag_scope & operator=(const ggml_trace_tag_scope &) = delete;
};
#endif
