#include "ggml-trace.h"
#include "ggml-impl.h"

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#define ggml_trace_getpid _getpid
#else
#include <unistd.h>
#define ggml_trace_getpid getpid
#endif

namespace {

struct trace_event {
    char         track[8];
    char         name[40];
    const char * tag;
    int          tid;
    int64_t      t0;
    int64_t      t1;
    int64_t      n;
};

// copy a string so that it can be written as a JSON string without escaping
void copy_name(char * dst, size_t size, const char * src) {
    size_t i = 0;
    for (; src && src[i] && i + 1 < size; i++) {
        const char c = src[i];
        dst[i] = (c < 0x20 || c > 0x7e || c == '"' || c == '\\') ? '_' : c;
    }
    dst[i] = '\0';
}

struct trace_state {
    static constexpr size_t n_block = 8192;

    std::mutex               mutex;
    std::vector<trace_event> events;
    FILE *                   file = nullptr;
    int                      pid  = 0;

    trace_state() {
        const char * env = getenv("GGML_TRACE");
        if (!env || !env[0]) {
            return;
        }
        pid = (int) ggml_trace_getpid();

        std::string path = env;
        const size_t pos = path.find("%p");
        if (pos != std::string::npos) {
            path.replace(pos, 2, std::to_string(pid));
        }

        file = ggml_fopen(path.c_str(), "wb");
        if (!file) {
            GGML_LOG_ERROR("%s: failed to open the trace file '%s'\n", __func__, path.c_str());
            return;
        }
        events.reserve(n_block);
        atexit(ggml_trace_flush);
    }

    // the mutex must be held
    void write() {
        for (const auto & e : events) {
            fprintf(file, "{\"pid\":%d,\"tid\":%d,\"track\":\"%s\",\"name\":\"%s\",\"tag\":\"%s\",\"t0\":%" PRId64 ",\"t1\":%" PRId64 ",\"n\":%" PRId64 "}\n",
                    pid, e.tid, e.track, e.name, e.tag ? e.tag : "", e.t0, e.t1, e.n);
        }
        events.clear();
        fflush(file);
    }
};

// never destroyed: device completion handlers can still record spans while the process exits
trace_state & state() {
    static trace_state * st = new trace_state();
    return *st;
}

std::atomic<const char *> g_tag { nullptr };

int thread_index() {
    static std::atomic<int> next { 0 };
    thread_local const int id = next++;
    return id;
}

} // namespace

bool ggml_trace_enabled(void) {
    static const bool enabled = state().file != nullptr;
    return enabled;
}

void ggml_trace_span(const char * track, const char * name, const char * tag, int64_t t_start_us, int64_t t_end_us, int64_t n) {
    if (!ggml_trace_enabled()) {
        return;
    }

    trace_event e;
    copy_name(e.track, sizeof(e.track), track);
    copy_name(e.name,  sizeof(e.name),  name);
    e.tag = tag;
    e.tid = thread_index();
    e.t0  = t_start_us;
    e.t1  = t_end_us;
    e.n   = n;

    trace_state & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.events.push_back(e);
    if (st.events.size() >= trace_state::n_block) {
        st.write();
    }
}

void ggml_trace_count(const char * name, int64_t n) {
    if (ggml_trace_enabled()) {
        const int64_t t = ggml_time_us();
        ggml_trace_span("count", name, ggml_trace_get_tag(), t, t, n);
    }
}

const char * ggml_trace_set_tag(const char * tag) {
    return g_tag.exchange(tag);
}

const char * ggml_trace_get_tag(void) {
    return g_tag.load();
}

void ggml_trace_flush(void) {
    if (ggml_trace_enabled()) {
        trace_state & st = state();
        std::lock_guard<std::mutex> lock(st.mutex);
        st.write();
    }
}
