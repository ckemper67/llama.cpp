#include "f16-gemm.h"

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "traits.h"
#include "vec.h"

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(GGML_USE_ACCELERATE)
#    include <Accelerate/Accelerate.h>
#endif

// matmul engines for f16 weights, picked per CPU: the first available entry of ggml_cpu_f16_gemm_impls is used
// (or the one named by GGML_CPU_F16_GEMM). each computes dst[N x M] (f32, row stride ldd floats) =
// x[N x K] (f16, packed) * w[M x K]^T (f16, packed), multithreaded by itself.
// below this many src1 rows, use ggml's f16 dot products instead of the gemm engine (GGML_CPU_F16_GEMM_MIN_N)
static int64_t ggml_cpu_f16_gemm_min_n(void) {
    static const int64_t n = [] {
        const char * env = getenv("GGML_CPU_F16_GEMM_MIN_N");
        // M1 Ultra, 5376 x 21504, 16 threads: N = 1: 1.3 ms vs 4.5 ms (BNNS), N = 8: 2.7 vs 5.0, N = 16: 6.1 vs 5.0
        return env ? (int64_t) atoll(env) : (int64_t) 16;
    }();
    return n;
}

struct ggml_cpu_f16_gemm_impl {
    const char * name;
    bool (*available)(void);
    bool (*mul_mat)(const ggml_fp16_t * x, const ggml_fp16_t * w, float * dst, int64_t N, int64_t M, int64_t K, int64_t ldd);
};

#if defined(GGML_USE_ACCELERATE) && defined(__APPLE__)
// Apple: BNNS runs f16 matmuls on the AMX units (M1-M3) / SME (M4); measured on M1 Ultra at 512 rows:
// 4.0-4.6 TFLOPS with x as the left operand, vs ~1.3 TFLOPS for the q4_K x q8_K CPU kernels.
// BNNSMatMul is deprecated in favour of BNNSGraph since macOS 15 but still available.
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wdeprecated-declarations"
static bool f16_gemm_bnns_available(void) {
    return true;
}

static BNNSNDArrayDescriptor f16_gemm_bnns_mat(void * p, BNNSDataType dt, int64_t rows, int64_t cols, int64_t ld) {
    BNNSNDArrayDescriptor m = {};
    m.layout    = BNNSDataLayoutRowMajorMatrix;
    m.size[0]   = cols;
    m.size[1]   = rows;
    m.stride[0] = 1;
    m.stride[1] = ld;
    m.data      = p;
    m.data_type = dt;
    return m;
}

static bool f16_gemm_bnns_mul_mat(const ggml_fp16_t * x, const ggml_fp16_t * w, float * dst, int64_t N, int64_t M, int64_t K, int64_t ldd) {
    BNNSNDArrayDescriptor A = f16_gemm_bnns_mat((void *) x,   BNNSDataTypeFloat16, N, K, K);
    BNNSNDArrayDescriptor B = f16_gemm_bnns_mat((void *) w,   BNNSDataTypeFloat16, M, K, K);
    BNNSNDArrayDescriptor C = f16_gemm_bnns_mat((void *) dst, BNNSDataTypeFloat32, N, M, ldd);

    // workspace: BNNSMatMul allocates internally when it is null
    return BNNSMatMul(false, true, 1.0f, &A, &B, &C, nullptr, nullptr) == 0;
}
#    pragma clang diagnostic pop
#endif

static const ggml_cpu_f16_gemm_impl ggml_cpu_f16_gemm_impls[] = {
#if defined(GGML_USE_ACCELERATE) && defined(__APPLE__)
    { "bnns", f16_gemm_bnns_available, f16_gemm_bnns_mul_mat },
#endif
    { nullptr, nullptr, nullptr },
};

static const ggml_cpu_f16_gemm_impl * ggml_cpu_f16_gemm_get_impl(void) {
    static const ggml_cpu_f16_gemm_impl * impl = [] () -> const ggml_cpu_f16_gemm_impl * {
        const char * env = getenv("GGML_CPU_F16_GEMM");
        if (!env || strcmp(env, "0") == 0) {
            return nullptr;
        }
        for (const auto * it = ggml_cpu_f16_gemm_impls; it->name; ++it) {
            if ((strcmp(env, "1") == 0 || strcmp(env, it->name) == 0) && it->available()) {
                GGML_LOG_INFO("ggml_cpu_f16_gemm: using %s for f16 weight matmuls\n", it->name);
                return it;
            }
        }
        GGML_LOG_WARN("ggml_cpu_f16_gemm: GGML_CPU_F16_GEMM=%s: no matching implementation available\n", env);
        return nullptr;
    }();
    return impl;
}

namespace ggml::cpu::f16_gemm {

// threads other than the one running the (internally multithreaded) matmul sleep instead of spinning in the
// graph barrier: on M1 Ultra, 15 spinning threads slow the BNNS matmul down by 14-22%
struct sleep_sync {
    std::mutex              mtx;
    std::condition_variable cv;
    uint64_t                gen = 0;
};

static sleep_sync g_sync;

class tensor_traits : public ggml::cpu::tensor_traits {
    bool work_size(int /* n_threads */, const struct ggml_tensor * op, size_t & size) override {
        // src1 converted to f16
        size = ggml_row_size(GGML_TYPE_F16, op->src[1]->ne[0]) * op->src[1]->ne[1];
        return true;
    }

    bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) override {
        if (op->op != GGML_OP_MUL_MAT) {
            return false;
        }

        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];

        const int64_t K = src0->ne[0];
        const int64_t M = src0->ne[1];
        const int64_t N = src1->ne[1];

        const int ith = params->ith;
        const int nth = params->nth;

        uint64_t gen;
        {
            std::lock_guard<std::mutex> lock(g_sync.mtx);
            gen = g_sync.gen;
        }

        // src1 rows to f16
        ggml_fp16_t * x = (ggml_fp16_t *) params->wdata;
        for (int64_t i = ith; i < N; i += nth) {
            ggml_fp32_to_fp16_row((const float *) ((const char *) src1->data + i*src1->nb[1]), x + i*K, K);
        }

        ggml_barrier(params->threadpool);

        if (N < ggml_cpu_f16_gemm_min_n()) {
            // few rows (decode): memory bound, and the gemm engines are slow here; split the weight rows over the threads
            const int64_t dm  = (M + nth - 1)/nth;
            const int64_t m0  = ith*dm;
            const int64_t m1  = std::min(M, m0 + dm);
            const size_t  ldd = op->nb[1]/sizeof(float);
            for (int64_t m = m0; m < m1; m++) {
                ggml_fp16_t * w = (ggml_fp16_t *) src0->data + m*K;
                for (int64_t n = 0; n < N; n++) {
                    ggml_vec_dot_f16((int) K, (float *) op->data + n*ldd + m, 0, w, 0, x + n*K, 0, 1);
                }
            }
            return true;
        }

        if (ith == 0) {
            const bool ok = ggml_cpu_f16_gemm_get_impl()->mul_mat(x, (const ggml_fp16_t *) src0->data, (float *) op->data, N, M, K, op->nb[1]/sizeof(float));
            GGML_ASSERT(ok && "f16 gemm failed");
            {
                std::lock_guard<std::mutex> lock(g_sync.mtx);
                g_sync.gen++;
            }
            g_sync.cv.notify_all();
        } else {
            std::unique_lock<std::mutex> lock(g_sync.mtx);
            g_sync.cv.wait(lock, [&] { return g_sync.gen != gen; });
        }

        return true;
    }
};

static tensor_traits g_traits;

}  // namespace ggml::cpu::f16_gemm

// buffer

static bool f16_gemm_supported_type(enum ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || ggml_get_type_traits(type)->to_float != nullptr;
}

static enum ggml_status ggml_backend_cpu_f16_gemm_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    tensor->extra = (void *) &ggml::cpu::f16_gemm::g_traits;

    GGML_UNUSED(buffer);
    return GGML_STATUS_SUCCESS;
}

// data is in the tensor's own type; whole rows are converted to f16 rows (tensor->data holds ne01 rows of ne00 f16)
static void ggml_backend_cpu_f16_gemm_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
                                                       const void * data, size_t offset, size_t size) {
    const size_t rs = ggml_row_size(tensor->type, tensor->ne[0]);
    GGML_ASSERT(offset % rs == 0 && size % rs == 0 && "f16 gemm: tensors must be set in whole rows");

    const int64_t K  = tensor->ne[0];
    const int64_t r0 = offset/rs;
    const int64_t nr = size/rs;

    ggml_fp16_t * dst = (ggml_fp16_t *) tensor->data + r0*K;

    if (tensor->type == GGML_TYPE_F16) {
        memcpy(dst, data, nr*K*sizeof(ggml_fp16_t));
    } else if (tensor->type == GGML_TYPE_F32) {
        ggml_fp32_to_fp16_row((const float *) data, dst, nr*K);
    } else {
        const auto * tr = ggml_get_type_traits(tensor->type);
        std::vector<float> tmp(K);
        for (int64_t r = 0; r < nr; r++) {
            tr->to_float((const char *) data + r*rs, tmp.data(), K);
            ggml_fp32_to_fp16_row(tmp.data(), dst + r*K, K);
        }
    }

    GGML_UNUSED(buffer);
}

static const char * ggml_backend_cpu_f16_gemm_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_F16_GEMM";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_f16_gemm_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);

    if (buffer == nullptr) {
        return nullptr;
    }

    buffer->buft              = buft;
    buffer->iface.init_tensor = ggml_backend_cpu_f16_gemm_buffer_init_tensor;
    buffer->iface.set_tensor  = ggml_backend_cpu_f16_gemm_buffer_set_tensor;
    buffer->iface.get_tensor  = nullptr;
    buffer->iface.cpy_tensor  = nullptr;
    return buffer;
}

static size_t ggml_backend_cpu_f16_gemm_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cpu_f16_gemm_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    return ggml_nelements(tensor)*sizeof(ggml_fp16_t);

    GGML_UNUSED(buft);
}

namespace ggml::cpu::f16_gemm {
class extra_buffer_type : ggml::cpu::extra_buffer_type {
    bool supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) override {
        if (op->op != GGML_OP_MUL_MAT) {
            return false;
        }
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];

        if (!src0->buffer || src0->buffer->buft != ggml_backend_cpu_f16_gemm_buffer_type()) {
            return false;
        }
        if (ggml_n_dims(src0) != 2 || !ggml_is_contiguous(src0) || !f16_gemm_supported_type(src0->type)) {
            return false;
        }
        if (src1->type != GGML_TYPE_F32 || src1->ne[2] != 1 || src1->ne[3] != 1 || src1->nb[0] != sizeof(float)) {
            return false;
        }
        if (src1->buffer && !ggml_backend_buft_is_host(src1->buffer->buft)) {
            return false;
        }
        if (op->type != GGML_TYPE_F32 || op->nb[0] != sizeof(float)) {
            return false;
        }
        return true;
    }

    ggml::cpu::tensor_traits * get_tensor_traits(const struct ggml_tensor * op) override {
        if (op->op == GGML_OP_MUL_MAT && op->src[0]->buffer && op->src[0]->buffer->buft == ggml_backend_cpu_f16_gemm_buffer_type()) {
            return (ggml::cpu::tensor_traits *) op->src[0]->extra;
        }
        return nullptr;
    }
};
}  // namespace ggml::cpu::f16_gemm

ggml_backend_buffer_type_t ggml_backend_cpu_f16_gemm_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type_f16_gemm = {
        /* .iface    = */ {
                           /* .get_name             = */ ggml_backend_cpu_f16_gemm_buffer_type_get_name,
                           /* .alloc_buffer         = */ ggml_backend_cpu_f16_gemm_buffer_type_alloc_buffer,
                           /* .alloc_buffer_n       = */ nullptr,
                           /* .get_alignment        = */ ggml_backend_cpu_f16_gemm_buffer_type_get_alignment,
                           /* .get_max_size         = */ nullptr,  // defaults to SIZE_MAX
                           /* .get_alloc_size       = */ ggml_backend_cpu_f16_gemm_buffer_type_get_alloc_size,
                           /* .get_alloc_size_n     = */ NULL,
                           /* .is_host              = */ nullptr,
                           },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ new ggml::cpu::f16_gemm::extra_buffer_type(),
    };

    if (!ggml_cpu_f16_gemm_get_impl()) {
        return nullptr;
    }

    return &ggml_backend_cpu_buffer_type_f16_gemm;
}
