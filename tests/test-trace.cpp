// GGML_TRACE: spans of several threads, tags and names end up complete and well-formed in the trace file

#include "ggml.h"
#include "ggml-trace.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

static std::string field(const std::string & line, const std::string & key) {
    const std::string pat = "\"" + key + "\":";
    size_t beg = line.find(pat);
    CHECK(beg != std::string::npos);
    beg += pat.size();
    if (line[beg] == '"') {
        const size_t end = line.find('"', beg + 1);
        return line.substr(beg + 1, end - beg - 1);
    }
    return line.substr(beg, line.find_first_of(",}", beg) - beg);
}

int main() {
    const std::string path = "test-trace.jsonl";
    std::remove(path.c_str());
#ifdef _WIN32
    _putenv_s("GGML_TRACE", path.c_str());
#else
    setenv("GGML_TRACE", path.c_str(), 1);
#endif

    ggml_time_init();
    CHECK(ggml_trace_enabled());

    // more spans than one block of the writer, from several threads
    const int n_threads = 4;
    const int n_spans   = 5000;
    std::vector<std::thread> threads;
    for (int i = 0; i < n_threads; i++) {
        threads.emplace_back([i]() {
            const std::string name = "thread-" + std::to_string(i);
            for (int j = 0; j < n_spans; j++) {
                ggml_trace_span("gpu", name.c_str(), nullptr, 10*j, 10*j + 5, j);
            }
        });
    }
    for (auto & t : threads) {
        t.join();
    }

    {
        ggml_trace_tag_scope tag("outer-tag");
        ggml_trace_scope outer("outer", 7);
        {
            ggml_trace_tag_scope tag_inner("inner-tag");
            ggml_trace_scope inner("inner \"quoted\"\n");
        }
        ggml_trace_count("tokens", 3);
    }
    CHECK(ggml_trace_get_tag() == nullptr);

    ggml_trace_flush();

    std::map<std::string, std::vector<std::string>> lines;
    std::ifstream f(path);
    CHECK(f.good());
    for (std::string line; std::getline(f, line); ) {
        CHECK(line.front() == '{' && line.back() == '}');
        lines[field(line, "name")].push_back(line);
    }

    for (int i = 0; i < n_threads; i++) {
        const auto & l = lines["thread-" + std::to_string(i)];
        CHECK(l.size() == (size_t) n_spans);
        for (int j = 0; j < n_spans; j++) {
            CHECK(field(l[j], "n")     == std::to_string(j));
            CHECK(field(l[j], "t1")    == std::to_string(10*j + 5));
            CHECK(field(l[j], "track") == "gpu");
            CHECK(field(l[j], "tid")   == field(l[0], "tid"));
        }
    }
    CHECK(field(lines["thread-0"][0], "tid") != field(lines["thread-1"][0], "tid"));

    const auto & outer = lines["outer"];
    const auto & inner = lines["inner _quoted__"];
    CHECK(outer.size() == 1 && inner.size() == 1 && lines["tokens"].size() == 1);
    CHECK(field(outer[0], "tag") == "outer-tag");
    CHECK(field(inner[0], "tag") == "inner-tag");
    CHECK(field(outer[0], "n")   == "7");
    CHECK(field(lines["tokens"][0], "track") == "count");
    CHECK(field(lines["tokens"][0], "n")     == "3");
    CHECK(std::stoll(field(outer[0], "t0")) <= std::stoll(field(inner[0], "t0")));
    CHECK(std::stoll(field(outer[0], "t1")) >= std::stoll(field(inner[0], "t1")));

    f.close();
    std::remove(path.c_str());
    printf("OK\n");
    return 0;
}
