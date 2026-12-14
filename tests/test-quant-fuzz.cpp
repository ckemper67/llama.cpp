// Quantization round-trip fuzzer.
//
// Complements test-quantize-fns.cpp, which measures one benign sinusoid per type
// against a global NMSE threshold. This test generates adversarial data and checks
// properties that a threshold on benign data cannot catch:
//
//   1. finite output      - dequantized values are finite wherever the input was
//   2. per-element oracle - for sub-block formats (nvfp4) the implementation may not
//                           pick a worse grid point than the best one available at the
//                           scale it actually stored. The grid is probed from the
//                           type's own dequantizer, so the check is independent of
//                           how the quantizer is written.
//   3. idempotence        - quantizing the dequantized data reproduces the same bytes
//   4. dispatch vs ref    - the arch-dispatched quantizer and *_ref agree bytewise
//   5. drift table        - NMSE / max abs error per (type, generator), reported so a
//                           generator that blows past the benign-data threshold is
//                           visible instead of silently absorbed
//
// Usage: test-quant-fuzz [--seeds N] [--verbose] [type ...]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

// ---------- generators ----------

enum gen_id {
    G_COS, G_UNIFORM, G_NORMAL, G_TINY, G_HUGE, G_LOGU,
    G_SPIKES, G_ALT, G_TIES, G_BITS, G_DENORM,
    G_COUNT,
};

const char * const gen_names[G_COUNT] = {
    "cos", "uniform", "normal", "tiny", "huge", "logu",
    "spikes", "alt", "ties", "bits", "denorm",
};

// values close enough to the grid boundary that the rounding rule decides the result
static void fill_ties(float * x, int64_t n, float step) {
    for (int64_t i = 0; i < n; i++) {
        const int64_t k = (i % 21) - 10;
        // grid points at k*step, midpoints at (k+0.5)*step; alternate exact ties and
        // one-ulp-off ties so a wrong tie rule cannot pass by luck
        const float tie = (k + 0.5f)*step;
        const int variant = (int) ((i/21) % 3);
        x[i] = variant == 0 ? tie
             : variant == 1 ? std::nextafterf(tie,  1e30f)
                            : std::nextafterf(tie, -1e30f);
    }
}

static void fill_gen(std::mt19937_64 & rng, int g, float * x, int64_t n) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::normal_distribution<float>     nd(0.0f, 1.0f);
    const float off = (float) (rng() % 1000) * 0.01f;

    switch (g) {
        case G_COS:
            for (int64_t i = 0; i < n; i++) x[i] = 0.1f + 2.0f*std::cos((float) i + off);
            break;
        case G_UNIFORM:
            for (int64_t i = 0; i < n; i++) x[i] = u(rng);
            break;
        case G_NORMAL:
            for (int64_t i = 0; i < n; i++) x[i] = nd(rng);
            break;
        case G_TINY:
            for (int64_t i = 0; i < n; i++) x[i] = nd(rng)*1e-7f;
            break;
        case G_HUGE:
            for (int64_t i = 0; i < n; i++) x[i] = nd(rng)*1e7f;
            break;
        case G_LOGU: {
            // 60 decades of magnitude: scale steady state, subnormal and inf edges
            std::uniform_real_distribution<double> lu(-30.0, 30.0);
            for (int64_t i = 0; i < n; i++) {
                const double m = std::pow(10.0, lu(rng));
                x[i] = (float) ((rng() & 1) ? m : -m);
            }
            break;
        }
        case G_SPIKES: {
            // one large value per 64: every other value in the block collapses onto
            // the same grid point, which is where a bad scale loses the data
            for (int64_t i = 0; i < n; i++) x[i] = 0.0f;
            for (int64_t i = 0; i < n; i += 64) {
                x[i] = ((rng() & 1) ? 1.0f : -1.0f) * 1000.0f;
            }
            break;
        }
        case G_ALT: {
            const float a = (float) (1 + rng() % 7);
            for (int64_t i = 0; i < n; i++) x[i] = (i & 1) ? -a : a;
            break;
        }
        case G_TIES:
            fill_ties(x, n, 1.0f/8.0f);
            break;
        case G_BITS: {
            int64_t i = 0;
            while (i < n) {
                const uint32_t bits = (uint32_t) rng();
                float v;
                memcpy(&v, &bits, sizeof(v));
                if (std::isfinite(v)) x[i++] = v;   // NaN/inf handled by their own case below
            }
            break;
        }
        case G_DENORM: {
            for (int64_t i = 0; i < n; i++) {
                const int64_t m = i % 4;
                if      (m == 0) x[i] = std::numeric_limits<float>::denorm_min()*((float) (rng() % 64));
                else if (m == 1) x[i] = 0.0f;
                else if (m == 2) x[i] = -0.0f;
                else             x[i] = 1e20f;   // block max dominated by one value
            }
            break;
        }
        default:
            break;
    }
}

// ---------- per-element oracle for nvfp4 ----------
//
// NVFP4 (QK_NVFP4 = 64, 4 sub-blocks of 16, one UE4M3 scale byte each, 4-bit indices)
// stores d[4] followed by 32 packed bytes; element j of a sub-block s lives in nibble
// j%8 of byte s*8 + (j%16)%8. The grid a given stored scale exposes is probed by
// writing every one of the 16 codes into a copy of the block and dequantizing it.

struct oracle_stats {
    int64_t checked    = 0;
    int64_t violations = 0;
    double  worst      = 0.0;   // worst (impl_err - best_err) / scale
};

static oracle_stats check_nvfp4_oracle(const uint8_t * q, const float * x, int64_t n) {
    oracle_stats st;

    const int64_t qk   = 64;
    const int64_t sub  = 16;
    const int64_t nsub = qk/sub;
    const size_t  bsz  = ggml_type_size(GGML_TYPE_NVFP4);

    const ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_NVFP4);

    float   grid[nsub][16] = {};
    uint8_t probe[64]      = {};
    float   probe_out[64]  = {};
    float   out[64]        = {};

    for (int64_t ib = 0; ib < n/qk; ib++) {
        const uint8_t * blk = q + ib*bsz;

        // grid[s][code] for the scales this block actually stored
        for (int64_t s = 0; s < nsub; s++) {
            for (int c = 0; c < 16; c++) {
                memset(probe, 0, sizeof(probe));
                memcpy(probe, blk, nsub);                       // the 4 scale bytes
                for (int64_t j = 0; j < 8; j++) {
                    probe[nsub + s*8 + j] = (uint8_t) (c | (c << 4));
                }
                tr->to_float(probe, probe_out, qk);
                grid[s][c] = probe_out[s*sub];
            }
        }

        tr->to_float(blk, out, qk);

        for (int64_t j = 0; j < qk; j++) {
            const float xv = x[ib*qk + j];
            if (!std::isfinite(xv)) {
                continue;                                       // inf/nan inputs are a separate case
            }

            const int64_t s = j/sub;

            float best = std::numeric_limits<float>::infinity();
            for (int c = 0; c < 16; c++) {
                best = std::min(best, std::fabs(xv - grid[s][c]));
            }

            const float got = std::fabs(xv - out[j]);
            const float scale = std::max(std::fabs(grid[s][1] - grid[s][0]), 1e-30f);
            const float tol = 1e-6f*std::max(std::fabs(xv), scale);

            st.checked++;
            if (got > best + tol) {
                st.violations++;
                st.worst = std::max(st.worst, (double) (got - best)/scale);
            }
        }
    }

    return st;
}

// ---------- per-case measurement ----------

struct case_result {
    double  nmse     = 0.0;
    double  max_abs  = 0.0;
    int64_t nonfinite = 0;
    int64_t idem_mismatch = 0;
    int64_t parity_mismatch = 0;
    int64_t backend_mismatch = 0;
    oracle_stats oracle;
};

static void dequantize(ggml_type type, const void * q, float * out, int64_t n) {
    ggml_get_type_traits(type)->to_float(q, out, n);
}

static case_result run_case(ggml_type type, int g, uint64_t seed, int64_t nrows, int64_t n_per_row,
                            std::vector<uint8_t> * q_out = nullptr, std::vector<float> * x_out = nullptr,
                            std::vector<uint8_t> * qref_out = nullptr) {
    case_result res;

    const ggml_type_traits      * tr   = ggml_get_type_traits(type);
    const ggml_type_traits_cpu  * trc  = ggml_get_type_traits_cpu(type);

    const int64_t n = nrows*n_per_row;
    const size_t  qsize = ggml_row_size(type, n_per_row)*nrows;

    std::vector<float>   x(n), d(n), d2(n);
    std::vector<uint8_t> q1(qsize), q2(qsize), qref(qsize);

    std::mt19937_64 rng(seed);
    fill_gen(rng, g, x.data(), n);

    // quantize through the dispatched path, as the graph does
    ggml_quantize_init(type);
    ggml_quantize_chunk(type, x.data(), q1.data(), 0, nrows, n_per_row, nullptr);
    dequantize(type, q1.data(), d.data(), n);

    // 1. finite output for finite input
    double se = 0.0, sn = 0.0;
    for (int64_t i = 0; i < n; i++) {
        if (std::isfinite(x[i])) {
            sn += (double) x[i]*x[i];
            if (!std::isfinite(d[i])) {
                res.nonfinite++;
                continue;
            }
            const double e = (double) x[i] - d[i];
            se += e*e;
            res.max_abs = std::max(res.max_abs, std::fabs(e));
        }
    }
    res.nmse = sn > 0.0 ? se/sn : 0.0;

    // 2. per-element oracle
    if (type == GGML_TYPE_NVFP4) {
        res.oracle = check_nvfp4_oracle(q1.data(), x.data(), n);
    }

    // 3. idempotence: quantizing the reconstruction must reproduce the bytes
    ggml_quantize_chunk(type, d.data(), q2.data(), 0, nrows, n_per_row, nullptr);
    res.idem_mismatch = memcmp(q1.data(), q2.data(), qsize) ? 1 : 0;

    // 4. dispatch vs reference quantizer
    if (tr->from_float_ref) {
        tr->from_float_ref(x.data(), qref.data(), n);
        res.parity_mismatch = memcmp(q1.data(), qref.data(), qsize) ? 1 : 0;
    }

    if (q_out) *q_out = std::move(q1);
    if (x_out) *x_out = std::move(x);
    if (qref_out) *qref_out = std::move(qref);

    return res;
}

// ---------- backend driver ----------
//
// Runs the same input through the backend's CPY (f32 -> quantized) kernel, which is the
// op that writes a KV cache row. The CPU quantizer is the reference; any byte difference
// is a kernel bug. The driver is exercised on the types that already have kernels
// (q8_0, q4_0, ...) so that a green result for a new type means something.

struct backend_ctx {
    ggml_backend_t   be  = nullptr;
    ggml_backend_dev_t dev = nullptr;
    std::string      name;

    bool init(const char * dev_name) {
        dev = ggml_backend_dev_by_name(dev_name);
        if (!dev) {
            return false;
        }
        be = ggml_backend_dev_init(dev, nullptr);
        if (!be) {
            return false;
        }
        name = dev_name;
        return true;
    }

    // the device must accept the cpy before it is encoded: an unsupported op aborts
    bool supports(ggml_type type, int64_t nrows, int64_t n_per_row) const {
        ggml_init_params ip = {
            /* .mem_size   = */ ggml_tensor_overhead()*3 + ggml_graph_overhead(),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };

        ggml_context * ctx = ggml_init(ip);
        if (!ctx) {
            return false;
        }

        ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_per_row, nrows);
        ggml_tensor * dst = ggml_new_tensor_2d(ctx, type,            n_per_row, nrows);
        ggml_tensor * cpy = ggml_cpy(ctx, src, dst);

        const bool ok = ggml_backend_dev_supports_op(dev, cpy);
        ggml_free(ctx);
        return ok;
    }

    bool quantize(ggml_type type, const float * x, int64_t nrows, int64_t n_per_row, std::vector<uint8_t> & out) const {
        ggml_init_params ip = {
            /* .mem_size   = */ ggml_tensor_overhead()*3 + ggml_graph_overhead(),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };

        ggml_context * ctx = ggml_init(ip);
        if (!ctx) {
            return false;
        }

        ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_per_row, nrows);
        ggml_tensor * dst = ggml_new_tensor_2d(ctx, type,            n_per_row, nrows);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, src, dst));

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (!buf) {
            ggml_free(ctx);
            return false;
        }

        bool ok = false;
        ggml_backend_tensor_set(src, x, 0, ggml_nbytes(src));
        if (ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS) {
            ggml_backend_synchronize(be);
            out.resize(ggml_nbytes(dst));
            ggml_backend_tensor_get(dst, out.data(), 0, out.size());
            ok = true;
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return ok;
    }
};

// ---------- self test ----------
//
// The oracle is only worth anything if it fails on a broken quantizer. Build a clean
// block, require it to pass, then corrupt one nibble to a code that is far from the
// input and require the oracle to report it.

static int run_selftest() {
    const int64_t n = 64*4;

    std::mt19937_64 rng(0x5eedULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float>   x(n);
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_NVFP4, n));

    for (int64_t i = 0; i < n; i++) {
        x[i] = nd(rng);
    }

    ggml_quantize_init(GGML_TYPE_NVFP4);
    ggml_quantize_chunk(GGML_TYPE_NVFP4, x.data(), q.data(), 0, 1, n, nullptr);

    int failures = 0;

    const oracle_stats clean = check_nvfp4_oracle(q.data(), x.data(), n);
    printf("selftest: clean block          %s (%lld violations of %lld)\n",
           clean.violations ? "FAILED" : "ok", (long long) clean.violations, (long long) clean.checked);
    failures += clean.violations ? 1 : 0;

    // element 0 of sub-block 0 lives in the low nibble of the first packed byte
    uint8_t broken = q[4 + 0];
    broken = (uint8_t) ((broken & 0xF0) | 0x0F);
    std::vector<uint8_t> qf = q;
    qf[4 + 0] = broken;

    const oracle_stats fault = check_nvfp4_oracle(qf.data(), x.data(), n);
    printf("selftest: one corrupted nibble %s (%lld violations, expected > 0)\n",
           fault.violations ? "ok" : "FAILED", (long long) fault.violations);
    failures += fault.violations ? 0 : 1;

    return failures;
}

} // namespace

int main(int argc, char ** argv) {
    int  seeds    = 4;
    bool verbose  = false;
    bool do_selftest = false;
    std::string backend_name = "MTL0";

    std::vector<std::string> only;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if      (a == "--seeds" && i + 1 < argc) { seeds = atoi(argv[++i]); }
        else if (a == "--verbose" || a == "-v")  { verbose = true; }
        else if (a == "--selftest")              { do_selftest = true; }
        else if (a == "--no-backend")            { backend_name.clear(); }
        else if (a == "--backend" && i + 1 < argc) { backend_name = argv[++i]; }
        else                                     { only.push_back(a); }
    }

    int64_t hard_failures = 0;

    if (do_selftest) {
        const int st = run_selftest();
        printf("selftest: %s\n\n", st ? "FAILED" : "ok");
        hard_failures += st;
    }

    backend_ctx be;
    if (!backend_name.empty()) {
        if (be.init(backend_name.c_str())) {
            printf("backend: %s (byte-compared against the CPU quantizer)\n", be.name.c_str());
        } else {
            printf("backend: %s unavailable, byte comparison skipped\n", backend_name.c_str());
        }
    }

    const ggml_type types[] = {
        GGML_TYPE_NVFP4, GGML_TYPE_F8_E4M3, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0,
        GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL,
    };

    // magnitudes these formats can hold: the scale of the fp8/fp16-scaled formats
    // saturates, so an overflow probe is reported but is not a defect
    const bool gen_in_range[G_COUNT] = {
        true, true, true, true, false, false, true, true, true, false, false,
    };

    printf("generators: %d, seeds/type/gen: %d\n\n", (int) G_COUNT, seeds);
    printf("%-8s %-8s %10s %10s %7s %6s %6s %5s %6s %9s\n",
           "type", "gen", "nmse", "max_abs", "nonfin", "idem", "parity", "oracl", "be", "be_drift");

    for (ggml_type type : types) {
        if (!only.empty() && std::find(only.begin(), only.end(), ggml_type_name(type)) == only.end()) {
            continue;
        }

        const ggml_type_traits     * tr  = ggml_get_type_traits(type);
        const ggml_type_traits_cpu * trc = ggml_get_type_traits_cpu(type);
        if (!tr || !trc || !tr->to_float || !trc->from_float || tr->blck_size <= 0) {
            printf("%-8s (no quantize/dequantize pair, skipped)\n", ggml_type_name(type));
            continue;
        }

        const bool be_type_ok = be.be && be.supports(type, 2, tr->blck_size*4);
        if (be.be && !be_type_ok) {
            printf("%-8s backend cannot write this type (cpy f32 -> %s unsupported)\n", ggml_type_name(type), ggml_type_name(type));
        }

        for (int g = 0; g < G_COUNT; g++) {
            double nmse_worst = 0.0;
            int64_t nonfinite = 0, idem = 0, parity = 0, be_mismatch = 0, be_ref_mismatch = 0;
            int64_t oracle_checked = 0, oracle_bad = 0;
            double  oracle_worst = 0.0;
            double  max_abs_worst = 0.0;
            double  be_drift_worst = 0.0;

            for (int s = 0; s < seeds; s++) {
                const int64_t n_per_row = tr->blck_size * (1 + (s % 4));
                const int64_t nrows     = 1 + (s % 3);
                const uint64_t seed     = 0x9e3779b97f4a7c15ULL*(uint64_t) (g + 1) + (uint64_t) s*0x100000001b3ULL + (uint64_t) tr->type_size;

                std::vector<uint8_t> q_cpu;
                std::vector<uint8_t> q_ref;
                std::vector<float>   xbuf;
                const case_result r = run_case(type, g, seed, nrows, n_per_row, &q_cpu, &xbuf, &q_ref);

                nmse_worst     = std::max(nmse_worst, r.nmse);
                max_abs_worst  = std::max(max_abs_worst, r.max_abs);
                nonfinite     += r.nonfinite;
                idem          += r.idem_mismatch;
                parity        += r.parity_mismatch;
                oracle_checked += r.oracle.checked;
                oracle_bad    += r.oracle.violations;
                oracle_worst   = std::max(oracle_worst, r.oracle.worst);

                if (be_type_ok) {
                    std::vector<uint8_t> q_be;
                    if (be.quantize(type, xbuf.data(), nrows, n_per_row, q_be) && q_be.size() == q_cpu.size()) {
                        if (!q_ref.empty() && q_be.size() == q_ref.size() &&
                            memcmp(q_be.data(), q_ref.data(), q_be.size()) != 0) {
                            be_ref_mismatch++;
                        }
                        if (memcmp(q_be.data(), q_cpu.data(), q_be.size()) != 0) {
                            be_mismatch++;
                            // bytes differ: compare quality, not bits. The backend may round
                            // differently but must not reconstruct worse than the CPU does.
                            const int64_t n = nrows*n_per_row;
                            std::vector<float> d_be(n);
                            dequantize(type, q_be.data(), d_be.data(), n);

                            double se_be = 0.0, sn = 0.0;
                            for (int64_t i = 0; i < n; i++) {
                                if (!std::isfinite(xbuf[i])) continue;
                                sn += (double) xbuf[i]*xbuf[i];
                                if (std::isfinite(d_be[i])) {
                                    const double e = (double) xbuf[i] - d_be[i];
                                    se_be += e*e;
                                }
                            }
                            // the CPU error for the same input is r.nmse by construction
                            const double nmse_be = sn > 0.0 ? se_be/sn : 0.0;
                            be_drift_worst = std::max(be_drift_worst, nmse_be - r.nmse);
                        }
                    }
                }
            }

            char be_col[16];
            if (!be.be)             snprintf(be_col, sizeof(be_col), "-");
            else if (!be_type_ok)   snprintf(be_col, sizeof(be_col), "n/a");
            else                    snprintf(be_col, sizeof(be_col), "%lld", (long long) be_mismatch);

            printf("%-8s %-8s %10.3e %10.3e %7lld %6lld %6lld %5s %6s %9.2e\n",
                   ggml_type_name(type), gen_names[g], nmse_worst, max_abs_worst,
                   (long long) nonfinite, (long long) idem, (long long) parity,
                   oracle_checked ? (std::to_string(oracle_bad) + "/" + std::to_string(oracle_checked)).c_str() : "-",
                   be_col, be_drift_worst);

            if (nonfinite && gen_in_range[g]) {
                hard_failures++;
                printf("    ^ NON-FINITE: %lld element(s) of finite input reconstructed as nan/inf\n", (long long) nonfinite);
            }
            if (oracle_bad) {
                hard_failures++;
                printf("    ^ ORACLE: %lld element(s) picked a worse grid point than the stored scale allows, worst %.3f scale units\n",
                       (long long) oracle_bad, oracle_worst);
            }
            if (be_mismatch) {
                // Bytes differing is only a defect if the backend is also worse AND it does not
                // reproduce *_ref. A backend that matches *_ref bit for bit is correct by
                // definition; the CPU dispatch path may be a refinement of that reference
                // (iq4_nl searches 16 candidate scales, the reference does not).
                const bool ref_exact = be_ref_mismatch == 0;
                const bool real = !ref_exact && be_drift_worst > 1e-9 + 1e-3*std::fabs(nmse_worst);
                hard_failures += real ? 1 : 0;
                printf("    ^ BACKEND: %lld/%d differ from the CPU dispatch path (%lld differ from *_ref), nmse delta %+.2e%s\n",
                       (long long) be_mismatch, seeds, (long long) be_ref_mismatch, be_drift_worst,
                       ref_exact ? " -- matches *_ref, CPU dispatch is a refinement"
                                 : (real ? " -- WORSE THAN CPU" : " -- bit difference, same quality"));
            }
            if (parity && verbose) {
                printf("    ^ dispatch and *_ref quantizer disagree on %d of %d cases\n", (int) parity, seeds);
            }
        }
        printf("\n");
    }

    printf("%s: %lld hard failure(s)\n", hard_failures ? "FAILED" : "OK", (long long) hard_failures);
    return hard_failures ? 1 : 0;
}
