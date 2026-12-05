// op-profile: per-ggml-op wall-clock time breakdown for a decode step.
//
// Loads a model, runs a prefill pass (uninstrumented), then runs n_predict
// decode steps with a cb_eval callback attached that times every node.
// Setting a callback forces the scheduler to synchronize after each node
// (see ggml_backend_sched_compute_splits in ggml-backend.cpp), so per-op
// timings here are relative/comparative, not representative of steady-state
// pipelined throughput -- cross-check the top few ops with
// GGML_METAL_OP_PROFILE=1 (GPU time per op group, Metal backend) or
// GGML_METAL_CAPTURE_COMPUTE for hardware-accurate absolute numbers.

#include "llama.h"
#include "ggml.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <algorithm>

using clock_type = std::chrono::steady_clock;

struct op_stat {
    uint64_t calls = 0;
    double   total_ms = 0.0;
};

// critical path (OPPROF_CRIT=1): the longest chain of dependent dispatches per decode step,
// from the nodes seen at "ask" time (returning false there forces no sync, so the step runs as usual)
struct crit_node {
    int depth = 0;
    const ggml_tensor * prev = nullptr;
};

static bool op_is_free(const ggml_tensor * t) {
    switch (t->op) {
        case GGML_OP_NONE: case GGML_OP_VIEW: case GGML_OP_RESHAPE: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE:
            return true;
        default:
            return false;
    }
}

struct crit_ctx {
    bool enabled = false;
    std::map<const ggml_tensor *, crit_node> nodes;
    int n_ops = 0;                   // dispatched ops this step
    const ggml_tensor * deepest = nullptr;
    // accumulated over the measured steps
    int steps = 0;
    long long sum_ops = 0, sum_len = 0;
    std::map<std::string, long long> path_ops;   // op name -> count on the critical path
    std::map<std::string, long long> path_names; // tensor name prefix -> count on the critical path

    void begin() { nodes.clear(); n_ops = 0; deepest = nullptr; }

    void add(const ggml_tensor * t) {
        crit_node n;
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const ggml_tensor * s = t->src[i];
            if (!s) continue;
            auto it = nodes.find(s);
            if (it != nodes.end() && it->second.depth >= n.depth) {
                n.depth = it->second.depth;
                n.prev  = s;
            }
        }
        if (t->view_src) {
            auto it = nodes.find(t->view_src);
            if (it != nodes.end() && it->second.depth >= n.depth) { n.depth = it->second.depth; n.prev = t->view_src; }
        }
        if (!op_is_free(t)) { n.depth++; n_ops++; }
        nodes[t] = n;
        if (!deepest || n.depth > nodes[deepest].depth) deepest = t;
    }

    void end() {
        if (!deepest) return;
        steps++; sum_ops += n_ops; sum_len += nodes[deepest].depth;
        for (const ggml_tensor * t = deepest; t; t = nodes[t].prev) {
            if (op_is_free(t)) continue;
            path_ops[ggml_op_name(t->op)]++;
            std::string nm = t->name;
            size_t d = nm.find('-');           // "Qcur-5" -> "Qcur"
            nm = d == std::string::npos ? nm : nm.substr(0, d);
            path_names[nm.empty() ? "(unnamed)" : nm]++;
        }
    }
};

static crit_ctx g_crit;

struct profile_ctx {
    std::map<std::string, op_stat> by_op;
    clock_type::time_point last;
    bool have_last = false;
    uint64_t total_calls = 0;
    double total_ms = 0.0;
    // false during prefill: skip timing/sync overhead until the decode loop begins
    bool active = false;
};

static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * pc = (profile_ctx *) user_data;

    if (!pc->active) {
        // don't force a per-node sync during (uninstrumented) prefill
        return false;
    }

    if (g_crit.enabled) {
        if (ask) {
            g_crit.add(t);
        }
        return false;
    }

    if (ask) {
        // we want timing data for every node
        return true;
    }

    auto now = clock_type::now();
    if (pc->have_last) {
        double ms = std::chrono::duration<double, std::milli>(now - pc->last).count();
        auto & st = pc->by_op[ggml_op_name(t->op)];
        st.calls++;
        st.total_ms += ms;
        pc->total_calls++;
        pc->total_ms += ms;
    }
    pc->last = now;
    pc->have_last = true;

    return true;
}

static void print_usage(const char * argv0) {
    fprintf(stderr,
        "\nusage: %s -m model.gguf [-n n_predict] [-ngl n_gpu_layers] [-c n_ctx] [prompt]\n\n"
        "Profiles per-ggml-op wall-clock time during decode (prefill excluded).\n",
        argv0);
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string prompt = "Explain how a Raft consensus leader election works, step by step.";
    int ngl = 999;
    int n_predict = 64;
    int n_ctx_arg = 4096;

    {
        int i = 1;
        for (; i < argc; i++) {
            if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
                model_path = argv[++i];
            } else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
                n_predict = atoi(argv[++i]);
            } else if (strcmp(argv[i], "-ngl") == 0 && i + 1 < argc) {
                ngl = atoi(argv[++i]);
            } else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) {
                n_ctx_arg = atoi(argv[++i]);
            } else if (strcmp(argv[i], "--crit") == 0) {
                g_crit.enabled = true;
            } else {
                break;
            }
        }
        if (model_path.empty()) {
            print_usage(argv[0]);
            return 1;
        }
        if (i < argc) {
            prompt = argv[i++];
            for (; i < argc; i++) {
                prompt += " ";
                prompt += argv[i];
            }
        }
    }

    ggml_backend_load_all();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = ngl;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (model == nullptr) {
        fprintf(stderr, "error: unable to load model\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    const int n_prompt = -llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), nullptr, 0, true, true);
    std::vector<llama_token> prompt_tokens(n_prompt);
    if (llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), prompt_tokens.data(), (int) prompt_tokens.size(), true, true) < 0) {
        fprintf(stderr, "error: failed to tokenize prompt\n");
        return 1;
    }

    profile_ctx pc;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx   = n_prompt + n_predict + n_ctx_arg;
    ctx_params.n_batch = std::max(n_prompt, 512);
    ctx_params.no_perf = false;
    // cb_eval must be set at context creation (no runtime setter). pc.active
    // stays false through prefill so the callback returns false on "ask" and
    // the scheduler doesn't pay per-node sync overhead until we flip it below.
    ctx_params.cb_eval = cb_eval;
    ctx_params.cb_eval_user_data = &pc;

    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (ctx == nullptr) {
        fprintf(stderr, "error: failed to create context\n");
        return 1;
    }

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    // prefill (uninstrumented: pc.active is still false)
    llama_batch batch = llama_batch_get_one(prompt_tokens.data(), (int) prompt_tokens.size());
    if (llama_decode(ctx, batch)) {
        fprintf(stderr, "error: prefill decode failed\n");
        return 1;
    }

    fprintf(stderr, "prefill done (%d tokens). starting instrumented decode of %d tokens...\n",
        n_prompt, n_predict);

    pc.active = true;
    g_crit.enabled = g_crit.enabled || getenv("OPPROF_CRIT") != nullptr;

    llama_token new_token_id = llama_sampler_sample(smpl, ctx, -1);

    const auto t_decode_start = clock_type::now();
    int n_decode = 0;
    for (int i = 0; i < n_predict; i++) {
        if (llama_vocab_is_eog(vocab, new_token_id)) {
            break;
        }
        llama_batch b1 = llama_batch_get_one(&new_token_id, 1);
        g_crit.begin();
        if (llama_decode(ctx, b1)) {
            fprintf(stderr, "error: decode failed at step %d\n", i);
            return 1;
        }
        n_decode++;
        g_crit.end();
        new_token_id = llama_sampler_sample(smpl, ctx, -1);
    }
    const auto t_decode_end = clock_type::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();

    if (g_crit.enabled && g_crit.steps > 0) {
        printf("\n=== critical path: %d decode steps, %.2f ms/token wall ===\n", g_crit.steps, wall_ms / n_decode);
        printf("dispatched ops per token: %.0f, critical path length: %.0f ops\n",
            (double) g_crit.sum_ops / g_crit.steps, (double) g_crit.sum_len / g_crit.steps);
        auto print_top = [&](const char * title, const std::map<std::string, long long> & m) {
            std::vector<std::pair<std::string, long long>> v(m.begin(), m.end());
            std::sort(v.begin(), v.end(), [](auto & a, auto & b) { return a.second > b.second; });
            printf("%s\n", title);
            for (size_t i = 0; i < v.size() && i < 30; i++) {
                printf("  %-28s %8.1f per token\n", v[i].first.c_str(), (double) v[i].second / g_crit.steps);
            }
        };
        print_top("critical path by op:", g_crit.path_ops);
        print_top("critical path by tensor name:", g_crit.path_names);
        llama_sampler_free(smpl);
        llama_free(ctx);
        llama_model_free(model);
        return 0;
    }

    // report
    std::vector<std::pair<std::string, op_stat>> rows(pc.by_op.begin(), pc.by_op.end());
    std::sort(rows.begin(), rows.end(), [](const auto & a, const auto & b) {
        return a.second.total_ms > b.second.total_ms;
    });

    printf("\n=== op-profile: %d decode steps, prompt=%d tokens ===\n", n_decode, n_prompt);
    printf("wall clock (decode loop, includes sync overhead from instrumentation): %.1f ms  (%.2f tok/s)\n",
        wall_ms, n_decode > 0 ? (1000.0 * n_decode / wall_ms) : 0.0);
    printf("sum of per-op instrumented time: %.1f ms (%.1fx wall -- sync-per-node overhead)\n\n",
        pc.total_ms, wall_ms > 0 ? pc.total_ms / wall_ms : 0.0);

    printf("%-24s %10s %12s %10s %10s\n", "op", "calls", "total_ms", "avg_us", "% total");
    printf("%-24s %10s %12s %10s %10s\n", "------------------------", "----------", "------------", "----------", "----------");
    for (auto & [name, st] : rows) {
        double pct = pc.total_ms > 0 ? 100.0 * st.total_ms / pc.total_ms : 0.0;
        double avg_us = st.calls > 0 ? (st.total_ms * 1000.0 / st.calls) : 0.0;
        printf("%-24s %10llu %12.2f %10.1f %9.1f%%\n",
            name.c_str(), (unsigned long long) st.calls, st.total_ms, avg_us, pct);
    }
    printf("\n");

    llama_perf_context_print(ctx);

    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);

    return 0;
}
