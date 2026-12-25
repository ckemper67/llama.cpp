// Decode steps of a few tokens at chosen KV lengths, for the "steps" command of kforge.py.
//
//   llama-kforge-steps <rows> <depths> <reps> <arguments of llama-server ...>
//   llama-kforge-steps 1,2,3,4,5,8 200,1000,4000 8 -m model.gguf -c 8192
//
// Every step decodes n tokens in one graph and outputs all of them, as the check of a draft does. With
// GGML_METAL_OP_PROFILE=1 and GGML_METAL_OP_UNITS=<file>, a line "#<tab>depth<tab>rows<tab>wall us" is added to that
// file after the units of each step. The steps that only fill the KV cache have the depth -1.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int> parse_list(const char * s) {
    std::vector<int> out;
    std::stringstream ss(s);
    for (std::string item; std::getline(ss, item, ',');) {
        out.push_back(std::atoi(item.c_str()));
    }
    return out;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    if (argc < 5) {
        fprintf(stderr, "usage: %s <rows> <depths> <reps> <arguments of llama-server ...>\n", argv[0]);
        return 1;
    }

    const std::vector<int> rows   = parse_list(argv[1]);
    const std::vector<int> depths = parse_list(argv[2]);
    const int              reps   = std::atoi(argv[3]);

    argv[3] = argv[0];

    common_params params;
    common_init();
    if (!common_params_parse(argc - 3, argv + 3, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    params.warmup     = false; // its graphs are not steps
    params.n_parallel = 1;

    if (rows.empty() || depths.empty() || reps < 1 || *std::min_element(rows.begin(), rows.end()) < 1 ||
        *std::max_element(rows.begin(), rows.end()) > params.n_ubatch || !std::is_sorted(depths.begin(), depths.end())) {
        fprintf(stderr, "error: rows must fit into one ubatch, depths must ascend, and reps must be at least 1\n");
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    auto init = common_init_from_params(params);
    llama_context * ctx = init->context();
    if (!ctx) {
        fprintf(stderr, "error: cannot load the model\n");
        return 1;
    }

    const char * units_path = getenv("GGML_METAL_OP_UNITS");
    FILE * units = units_path && units_path[0] ? fopen(units_path, "a") : nullptr;

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));

    std::mt19937 rng(42);
    std::uniform_int_distribution<llama_token> token(0, n_vocab - 1);

    common_batch batch(ctx);
    int n_past = 0;

    const auto step = [&](int n, int depth) {
        batch.clear();
        for (int i = 0; i < n; i++) {
            batch.add(token(rng), n_past + i, 0, depth >= 0 || i == n - 1);
        }
        const int64_t t0 = ggml_time_us();
        const int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        llama_synchronize(ctx);
        const int64_t us = ggml_time_us() - t0;
        if (ret != 0) {
            fprintf(stderr, "error: cannot decode %d tokens after %d, ret = %d\n", n, n_past, ret);
            return false;
        }
        n_past += n;
        for (FILE * f : { units, depth >= 0 ? stdout : nullptr }) {
            if (f) {
                fprintf(f, "#\t%d\t%d\t%lld\n", depth, n, (long long) us);
                fflush(f);
            }
        }
        return true;
    };

    for (const int depth : depths) {
        while (n_past < depth) {
            if (!step(std::min(params.n_ubatch, depth - n_past), -1)) {
                return 1;
            }
        }
        // all sizes in every pass: a slow moment of the machine does not hit one size only
        for (int r = 0; r < reps; r++) {
            for (const int n : rows) {
                if (!step(n, depth)) {
                    return 1;
                }
            }
        }
    }

    if (units) {
        fclose(units);
    }
    return 0;
}
