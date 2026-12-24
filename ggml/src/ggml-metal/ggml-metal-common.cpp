#include "ggml-metal-common.h"
#include "ggml-metal-device.h"
#include "ggml-metal-tuning.h"
#include "ggml-metal-fusion.h"
#include "ggml-metal-impl.h"

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <vector>

// must stay in sync with the kernel_fwht_<type>_<N> templates in misc.metal. Widths up to
// 512 run on the simdgroup kernel and need no threadgroup memory. The wider ones allocate
// float[N] per threadgroup, so they are only available where that fits.
static bool ggml_metal_fwht_supported_size(int64_t n, size_t max_tg_mem) {
    if (n == 64 || n == 128 || n == 256 || n == 512) {
        return true;
    }

    if (n == 1024 || n == 2048 || n == 4096 || n == 8192) {
        return (size_t) n * sizeof(float) <= max_tg_mem;
    }

    return false;
}

// the FWHT kernels handle a Hadamard-hinted MUL_MAT only under these conditions. supports_op
// and the dispatch must ask the same question: an F16 src1 that is admitted but then falls
// through reaches the generic path, which has no F32 src0 by F16 src1 kernel.
bool ggml_metal_op_mul_mat_use_fwht(const struct ggml_tensor * op, size_t max_tg_mem) {
    return ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD && op->type == GGML_TYPE_F32 &&
           (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) && ggml_is_contiguous(op->src[1]) &&
           ggml_is_contiguous(op) && ggml_are_same_shape(op->src[1], op) &&
           ggml_metal_fwht_supported_size(op->src[1]->ne[0], max_tg_mem);
}

bool ggml_metal_op_mul_mat_use_mm(const struct ggml_tensor * op, bool has_simdgroup_mm) {
    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne11 = op->src[1]->ne[1];

    return !ggml_is_transposed(op->src[0]) &&
           !ggml_is_transposed(op->src[1]) &&
           has_simdgroup_mm && ne11 > 8 && ne00 >= 32;
}

// the f32 src1 reads of kernel_mul_mm slow down sharply once src1 outgrows the system-level cache
// (M1 Ultra: between 25 and 34 MB at 512 rows), e.g. the gemma-4-31B ffn_down at 512 tokens (K = 21504)
// runs at 9.2 TFLOPS with f32 src1 and 14.0 with f16, and below that f16 src1 is still a few percent
// faster. above a per-chip size (ggml_metal_tuning::mul_mm_src1_f16_min) the mat-mat kernel reads an
// f16 copy of src1 instead; the result is the same, since the f32 kernel rounds src1 to f16 when it
// stages it in threadgroup memory. not with the tensor API kernel, which reads src1 without rounding it
// GGML_METAL_MUL_MM_SRC1_F16_DISABLE=1 turns this off (for A/B comparisons)
bool ggml_metal_op_mul_mat_use_src1_f16(const struct ggml_tensor * op, const struct ggml_metal_device_props * props) {
    static const bool disabled = getenv("GGML_METAL_MUL_MM_SRC1_F16_DISABLE") != nullptr;

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    // bf16 src0 stages src1 as bfloat, there is no kernel_mul_mm_bf16_f16
    // an op that asks for f32 or bf16 precision of src1 has its own kernels, the f16 copy would round it
    return !disabled && !props->has_tensor &&
        ggml_prec_get_src(op, 1) != GGML_PREC_F32 && ggml_prec_get_src(op, 1) != GGML_PREC_BF16 &&
        src1->type == GGML_TYPE_F32 && src0->type != GGML_TYPE_BF16 &&
        src1->ne[0] % 4 == 0 && src1->nb[0] == sizeof(float) &&
        src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 && src1->nb[3] % 16 == 0 &&
        // batched src1 only when it is strided (e.g. a permuted view with a power of two row stride, DSV4
        // attn_wo_a: 5.4 -> 2.3 ms at 512 tokens); a dense batch reads as fast as its copy
        (src1->ne[2]*src1->ne[3] == 1 || !ggml_is_contiguous(src1)) &&
        ggml_nbytes(src1) >= ggml_metal_tuning::mul_mm_src1_f16_min(props->device_id);
}

// the f32 src1 of the down projection of the routed experts is one row per (token, used expert), 6x the size of
// the one of gate and up, and kernel_mul_mm_id gathers rows of it by id: at 2048 tokens that is 100 MB of f32
// GGML_METAL_MUL_MM_ID_SRC1_F16_DISABLE=1 turns this off (for A/B comparisons)
bool ggml_metal_op_mul_mat_id_use_src1_f16(const struct ggml_tensor * op, const struct ggml_metal_device_props * props) {
    static const bool disabled = getenv("GGML_METAL_MUL_MM_ID_SRC1_F16_DISABLE") != nullptr;

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    // an op that asks for f32 or bf16 precision of src1 has its own kernels, the f16 copy would round it
    return !disabled && !props->has_tensor && ggml_metal_op_mul_mat_id_use_mm(op, props->has_simdgroup_mm) &&
        ggml_prec_get_src(op, 1) != GGML_PREC_F32 && ggml_prec_get_src(op, 1) != GGML_PREC_BF16 &&
        src1->type == GGML_TYPE_F32 && src0->type != GGML_TYPE_BF16 &&
        src1->ne[3] == 1 &&
        src1->ne[0] % 4 == 0 && src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 &&
        ggml_nbytes(src1) >= ggml_metal_tuning::mul_mm_src1_f16_min(props->device_id);
}

// the tiles of kernel_mul_mm_id gather their 32 src1 rows by id: rows 4 KB (down) to 8 KB (gate, up) apart, a pattern
// that cost the down projection 40% of its time at 2048 tokens. with the f16 copy ordered like the id list a tile reads
// contiguous rows (GGML_METAL_MUL_MM_ID_SORT_DISABLE=1 turns it off). only for a src1 with a row per used expert: for
// gate and up (one row per token, broadcast over the experts) the copy is 6x larger than src1 and measured no faster
bool ggml_metal_op_mul_mat_id_use_src1_sorted(const struct ggml_tensor * op, const struct ggml_metal_device_props * props) {
    static const bool disabled = getenv("GGML_METAL_MUL_MM_ID_SORT_DISABLE") != nullptr;

    return !disabled && op->src[1]->ne[1] > 1 && ggml_metal_op_mul_mat_id_use_src1_f16(op, props);
}

bool ggml_metal_op_mul_mat_id_use_mm(const struct ggml_tensor * op, bool has_simdgroup_mm) {
    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne02 = op->src[0]->ne[2];
    const int64_t ne20 = op->src[2]->ne[0];
    const int64_t ne21 = op->src[2]->ne[1];

    // the grouped kernel amortizes the expert-map setup over the (token, expert) pairs:
    // at 128 pairs it already beats the per-pair mat-vec kernel, well below 32 tokens
    // when a token uses many experts. only for the numbers of used experts that kernel_mul_mm_id_map0 is
    // instantiated for (see the end of mul_mm.metal); other numbers keep the mat-vec kernel below 32 tokens
    const bool has_map0 = ne20 == 1 || ne20 == 2 || ne20 == 4 || ne20 == 5 || ne20 == 6 || ne20 == 8 ||
                          ne20 == 9 || ne20 == 10 || ne20 == 16 || ne20 == 22;

    return has_simdgroup_mm && ne00 >= 64 && ne02 <= 1024 && (ne21 >= 32 || (has_map0 && ne20*ne21 >= 128));
}

// the most src1 rows of the few-row MMA kernels
static constexpr int64_t GGML_METAL_MMA_ROWS_MAX = 16;

// src1 rows per 8x8 simdgroup matrix tile of the few-row MMA kernels
static constexpr int64_t GGML_METAL_MMA_TILE_ROWS = 8;

// weights per K step of the q5_K and generic few-row MMA kernels
static constexpr int64_t GGML_METAL_MMA_K_CHUNK = 64;

enum ggml_metal_mma_kind ggml_metal_mul_mv_mma_kind(enum ggml_type type, int rt) {
    if (type == GGML_TYPE_Q4_0 || (type == GGML_TYPE_Q8_0 && rt == 1) || type == GGML_TYPE_F8_E4M3) {
        return GGML_METAL_MMA_KIND_BLK;
    }
    return type == GGML_TYPE_Q5_K ? GGML_METAL_MMA_KIND_Q5_K : GGML_METAL_MMA_KIND_GEN;
}

int ggml_metal_mul_mv_mma_rt(const struct ggml_tensor * op) {
    return op->src[1]->ne[1] > GGML_METAL_MMA_TILE_ROWS ? 2 : 1;
}

static bool ggml_metal_mul_mv_mma_type_supported(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_MXFP8:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

int64_t ggml_metal_mul_mv_mma_k_step(enum ggml_type type, int rt) {
    if (!ggml_metal_mul_mv_mma_type_supported(type)) {
        return 0;
    }
    if (type == GGML_TYPE_F8_E4M3) {
        return 32;
    }
    return ggml_metal_mul_mv_mma_kind(type, rt) == GGML_METAL_MMA_KIND_BLK ? ggml_blck_size(type) : GGML_METAL_MMA_K_CHUNK;
}

static bool ggml_metal_op_mul_mat_mma_type_supported(const struct ggml_tensor * op) {
    return ggml_metal_mul_mv_mma_k_step(op->src[0]->type, ggml_metal_mul_mv_mma_rt(op)) > 0;
}

static bool ggml_metal_op_mul_mat_mma_type_ok(const struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const int64_t step = ggml_metal_mul_mv_mma_k_step(src0->type, ggml_metal_mul_mv_mma_rt(op));

    return step > 0 && src0->ne[0] % step == 0 && src0->nb[0] == ggml_type_size(src0->type);
}

// GGML_METAL_F32_FEW_ROWS_DISABLE=1 restores the kernel choice for a f32 src0 at 2 to 5 rows (for A/B comparisons)
static bool ggml_metal_f32_few_rows() {
    static const bool disabled = getenv("GGML_METAL_F32_FEW_ROWS_DISABLE") != nullptr;

    return !disabled;
}

// a small f32 src0 (MoE routers and gates) with a few src1 rows: one mat-vec per row. it splits K over up to 128 threads,
// kernel_mul_mv_ext over 8, whose long chain of loads is all the time there is at this size
// M1 Ultra, K = 2048, 4 rows: 1 output 19 -> 4 us, 60 outputs 20 -> 6 us
bool ggml_metal_op_mul_mat_use_f32_mv(const struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    return ggml_metal_f32_few_rows() && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
        src0->ne[0] >= 128 && src1->ne[1] >= 2 && src1->ne[1] <= 8 && src0->ne[1]*src1->ne[1] <= 512 &&
        src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float);
}

// the fewest src1 rows at which the few-row MMA kernels beat the mat-vec kernels (measured on an M3 Ultra)
static int64_t ggml_metal_mul_mv_mma_rows_min(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            // M1 Ultra, 4 rows: 2048 x 1024 19.3 -> 11.7 us, 4096 x 4096 73 -> 59 us (6 on an M3 Ultra)
            return ggml_metal_f32_few_rows() ? 2 : 6;
        case GGML_TYPE_TQ2_0:
            return 5;
        case GGML_TYPE_BF16:
            return 4;
        case GGML_TYPE_F16:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            return 3;
        default:
            return 2;
    }
}

bool ggml_metal_op_mul_mat_use_sb(const struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];

    if (src1->type != GGML_TYPE_F32 || src1->nb[0] != sizeof(float) || ne00 % N_MM_SB_NK != 0 ||
        ne11 < N_MM_SB_NE11_MIN || ne11 > N_MM_SB_NE11_MAX) {
        return false;
    }

    switch (src0->type) {
        // types without a few-row MMA kernel
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return ne11 > 8 || ne00*ne01 >= (ne11 >= 6 ? N_MM_SB_NE_MIN_6 : N_MM_SB_NE_MIN_5);
        // the few-row MMA Q5_K kernel for 9..16 rows is ~2x slower than kernel_mul_mm_sb from
        // 8192 rows on M1 Ultra (e.g. 17408 x 5120: 820-852 us vs 406-412 us)
        case GGML_TYPE_Q5_K:
            return ne11 > 8 && ne01 >= 8192;
        default:
            return false;
    }
}

bool ggml_metal_op_mul_mat_can_mma(const struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    // the batch shape goes into int16 function constants
    const bool batch_ok = src1->ne[2] <= INT16_MAX && src1->ne[2]/src0->ne[2] <= INT16_MAX && src1->ne[3]/src0->ne[3] <= INT16_MAX;

    return ggml_metal_op_mul_mat_may_use_mma(op) && ggml_metal_op_mul_mat_mma_type_ok(op) && batch_ok &&
        ((uintptr_t) src0->data) % 2 == 0 && src1->ne[1] <= GGML_METAL_MMA_ROWS_MAX &&
        !ggml_is_transposed(src0) && !ggml_is_transposed(src1) &&
        src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 && src1->nb[3] % 16 == 0;
}

bool ggml_metal_op_mul_mat_use_mma(const struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    if (ggml_metal_op_mul_mat_use_sb(op) || ggml_metal_op_mul_mat_use_f32_mv(op)) {
        return false;
    }

    // Q5_K at 2 rows: the mat-vec kernel is faster from 4096 rows on M1 Ultra (e.g. 5120 x 17408:
    // 206 us vs 271 us)
    if (src0->type == GGML_TYPE_Q5_K && src1->ne[1] == 2 && src0->ne[1] >= 4096) {
        return false;
    }

    return src1->ne[1] >= ggml_metal_mul_mv_mma_rows_min(src0->type) && ggml_metal_op_mul_mat_can_mma(op);
}

bool ggml_metal_op_mul_mat_may_use_mma(const struct ggml_tensor * op) {
    return ggml_metal_op_mul_mat_mma_type_supported(op) && op->src[1]->type == GGML_TYPE_F32;
}

// represents a memory range (i.e. an interval from a starting address p0 to an ending address p1 in a given buffer pb)
// the type indicates whether it is a source range (i.e. ops read data from it) or a destination range (i.e. ops write data to it)
struct ggml_mem_range {
    uint64_t pb; // buffer id

    uint64_t p0; // begin
    uint64_t p1; // end

    ggml_mem_range_type pt;
};

struct ggml_mem_ranges {
    std::vector<ggml_mem_range> ranges;

    int debug = 0;
};

ggml_mem_ranges_t ggml_mem_ranges_init(int debug) {
    auto * res = new ggml_mem_ranges;

    res->ranges.reserve(256);
    res->debug = debug;

    return res;
}

void ggml_mem_ranges_free(ggml_mem_ranges_t mrs) {
    delete mrs;
}

void ggml_mem_ranges_reset(ggml_mem_ranges_t mrs) {
    mrs->ranges.clear();
}

static bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, ggml_mem_range mr) {
    mrs->ranges.push_back(mr);

    return true;
}

static ggml_mem_range ggml_mem_range_from_tensor(const ggml_tensor * tensor, ggml_mem_range_type pt) {
    // always use the base tensor
    tensor = tensor->view_src ? tensor->view_src : tensor;

    GGML_ASSERT(!tensor->view_src);

    ggml_mem_range mr;

    if (tensor->buffer) {
        // when the tensor is allocated, use the actual memory address range in the buffer
        //
        // take the actual allocated size with ggml_backend_buft_get_alloc_size()
        // this can be larger than the tensor size if the buffer type allocates extra memory
        // ref: https://github.com/ggml-org/llama.cpp/pull/15966
        mr = {
            /*.pb =*/ (uint64_t) tensor->buffer,
            /*.p0 =*/ (uint64_t) tensor->data,
            /*.p1 =*/ (uint64_t) tensor->data + ggml_backend_buft_get_alloc_size(tensor->buffer->buft, tensor),
            /*.pt =*/ pt,
        };
    } else {
        // otherwise, the pointer address is used as an unique id of the memory ranges
        //   that the tensor will be using when it is allocated
        mr = {
            /*.pb =*/ (uint64_t) tensor,
            /*.p0 =*/ 0,    //
            /*.p1 =*/ 1024, // [0, 1024) is a dummy range, not used
            /*.pt =*/ pt,
        };
    };

    return mr;
}

static ggml_mem_range ggml_mem_range_from_tensor_src(const ggml_tensor * tensor) {
    return ggml_mem_range_from_tensor(tensor, MEM_RANGE_TYPE_SRC);
}

static ggml_mem_range ggml_mem_range_from_tensor_dst(const ggml_tensor * tensor) {
    return ggml_mem_range_from_tensor(tensor, MEM_RANGE_TYPE_DST);
}

static bool ggml_mem_ranges_add_src(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_src(tensor);

    if (mrs->debug > 2) {
        GGML_LOG_DEBUG("%s: add src range buf=%lld, [%lld, %lld)\n", __func__, mr.pb, mr.p0, mr.p1);
    }

    return ggml_mem_ranges_add(mrs, mr);
}

static bool ggml_mem_ranges_add_dst(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_dst(tensor);

    if (mrs->debug > 2) {
        GGML_LOG_DEBUG("%s: add dst range buf=%lld, [%lld, %lld)\n", __func__, mr.pb, mr.p0, mr.p1);
    }

    return ggml_mem_ranges_add(mrs, mr);
}

bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i]) {
            ggml_mem_ranges_add_src(mrs, tensor->src[i]);
        }
    }

    return ggml_mem_ranges_add_dst(mrs, tensor);
}

static bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, ggml_mem_range mr) {
    for (size_t i = 0; i < mrs->ranges.size(); i++) {
        const auto & cmp = mrs->ranges[i];

        // two memory ranges cannot intersect if they are in different buffers
        if (mr.pb != cmp.pb) {
            continue;
        }

        // intersecting source ranges are allowed
        if (mr.pt == MEM_RANGE_TYPE_SRC && cmp.pt == MEM_RANGE_TYPE_SRC) {
            continue;
        }

        // the ranges are half-open: ranges that only touch do not intersect
        if (mr.p0 < cmp.p1 && mr.p1 > cmp.p0) {
            if (mrs->debug > 2) {
                GGML_LOG_DEBUG("%s: the %s range buf=%lld, [%lld, %lld) overlaps with a previous %s range buf=%lld, [%lld, %lld)\n",
                        __func__,
                        mr.pt == MEM_RANGE_TYPE_SRC ? "src" : "dst",
                        mr.pb, mr.p0, mr.p1,
                        cmp.pt == MEM_RANGE_TYPE_SRC ? "src" : "dst",
                        cmp.pb, cmp.p0, cmp.p1);
            }

            return false;
        }
    }

    return true;
}

static bool ggml_mem_ranges_check_src(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_src(tensor);

    const bool res = ggml_mem_ranges_check(mrs, mr);

    return res;
}

static bool ggml_mem_ranges_check_dst(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_dst(tensor);

    const bool res = ggml_mem_ranges_check(mrs, mr);

    return res;
}

bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i]) {
            if (!ggml_mem_ranges_check_src(mrs, tensor->src[i])) {
                return false;
            }
        }
    }

    return ggml_mem_ranges_check_dst(mrs, tensor);
}

struct node_info {
    ggml_tensor * node;

    std::vector<ggml_tensor *> fused;

    ggml_op op() const {
        return node->op;
    }

    const ggml_tensor * dst() const {
        return fused.empty() ? node : fused.back();
    }

    bool is_empty() const {
        return ggml_op_is_empty(node->op);
    }

    void add_fused(ggml_tensor * t) {
        fused.push_back(t);
    }

    bool is_output(const ggml_tensor * t) const {
        if (t == node) {
            return true;
        }
        for (const auto * f : fused) {
            if (t == f) {
                return true;
            }
        }
        return false;
    }
};

// a packed MUL_MAT + ADD with nothing between them (the ADD consumes the mat-mul) - the reorder may hoist the
// mat-mul without the ADD
static bool ggml_metal_node_is_mul_mat_add(const node_info & node) {
    if (node.op() != GGML_OP_MUL_MAT || node.fused.size() != 1) {
        return false;
    }
    const ggml_tensor * add = node.fused[0];
    return add->op == GGML_OP_ADD && (add->src[0] == node.node || add->src[1] == node.node);
}

// helper to add node src and dst ranges
static bool h_add(ggml_mem_ranges_t mrs, const node_info & node) {
    // only external sources matter: sources produced by the fused group are internal
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const ggml_tensor * src = node.node->src[i];
        if (src && !node.is_output(src)) {
            if (!ggml_mem_ranges_add_src(mrs, src)) {
                return false;
            }
        }
    }

    for (const auto * fused : node.fused) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const ggml_tensor * src = fused->src[i];
            if (src && !node.is_output(src)) {
                if (!ggml_mem_ranges_add_src(mrs, src)) {
                    return false;
                }
            }
        }
    }

    // all fused tensors are produced by the fused kernel
    if (!ggml_mem_ranges_add_dst(mrs, node.node)) {
        return false;
    }
    for (const auto * fused : node.fused) {
        if (!ggml_mem_ranges_add_dst(mrs, fused)) {
            return false;
        }
    }

    return true;
}

// helper to check if a node can run concurrently with the existing set of nodes
static bool h_check(ggml_mem_ranges_t mrs, const node_info & node) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const ggml_tensor * src = node.node->src[i];
        if (src && !node.is_output(src)) {
            if (!ggml_mem_ranges_check_src(mrs, src)) {
                return false;
            }
        }
    }

    for (const auto * fused : node.fused) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const ggml_tensor * src = fused->src[i];
            if (src && !node.is_output(src)) {
                if (!ggml_mem_ranges_check_src(mrs, src)) {
                    return false;
                }
            }
        }
    }

    if (!ggml_mem_ranges_check_dst(mrs, node.node)) {
        return false;
    }
    for (const auto * fused : node.fused) {
        if (!ggml_mem_ranges_check_dst(mrs, fused)) {
            return false;
        }
    }

    return true;
}

// nodes may grow: a split pack appends its hoisted head
static std::vector<int> ggml_metal_graph_optimize_reorder(std::vector<node_info> & nodes) {
    // perform reorders only across these types of ops
    // can be expanded when needed
    const auto & h_safe = [](ggml_op op) {
        switch (op) {
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID:
            case GGML_OP_ROPE:
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM:
            case GGML_OP_L2_CLIP:
            case GGML_OP_DEPTH_ATTN:
            case GGML_OP_SHORT_CONV:
            case GGML_OP_CONV_STATE_STORE:
            case GGML_OP_MOE_REDUCE:
            case GGML_OP_LOOP_CTRL_GATE:
            case GGML_OP_LOOP_CTRL_APPLY:
            case GGML_OP_REL_POS_MASK:
            case GGML_OP_SUM_ROWS:
            case GGML_OP_SSM_CONV:
            case GGML_OP_SSM_SCAN:
            case GGML_OP_CLAMP:
            case GGML_OP_TRI:
            case GGML_OP_DIAG:
            case GGML_OP_MUL:
            case GGML_OP_ADD:
            case GGML_OP_SUB:
            case GGML_OP_DIV:
            case GGML_OP_GLU:
            case GGML_OP_SCALE:
            case GGML_OP_UNARY:
            case GGML_OP_GET_ROWS:
            case GGML_OP_SET_ROWS:
            case GGML_OP_SET:
            case GGML_OP_CPY:
            case GGML_OP_CONT:
            case GGML_OP_REPEAT:
                return true;
            default:
                return ggml_op_is_empty(op);
        }
    };

    const int n = nodes.size();

    // split packs append to nodes: no reallocation, node0 and node1 below are references into it
    nodes.reserve(2*n);

    std::vector<int> res;
    res.reserve(n);

    std::vector<bool> used(n, false);

    // the memory ranges for the set of currently concurrent nodes
    ggml_mem_ranges_t mrs0 = ggml_mem_ranges_init(0);

    // the memory ranges for the set of nodes that haven't been processed yet, when looking forward for a node to reorder
    ggml_mem_ranges_t mrs1 = ggml_mem_ranges_init(0);

    for (int i0 = 0; i0 < n; i0++) {
        if (used[i0]) {
            continue;
        }

        const auto & node0 = nodes[i0];

        // the node is not concurrent with the existing concurrent set, so we have to "put a barrier" (i.e reset mrs0)
        // but before we do that, look forward for some other nodes that can be added to the concurrent set mrs0
        //
        // note: we can always add empty nodes to the concurrent set as they don't read nor write anything
        if (!node0.is_empty() && !h_check(mrs0, node0)) {
            // this will hold the set of memory ranges from the nodes that haven't been processed yet
            // if a node is not concurrent with this set, we cannot reorder it
            ggml_mem_ranges_reset(mrs1);

            // initialize it with the current node
            h_add(mrs1, node0);

            // that many nodes forward to search for a concurrent node
            constexpr int N_FORWARD = 64;

            for (int i1 = i0 + 1; i1 < i0 + N_FORWARD && i1 < n; i1++) {
                if (used[i1]) {
                    continue;
                }

                const auto & node1 = nodes[i1];

                // disallow reordering of certain ops
                if (!h_safe(node1.op())) {
                    break;
                }

                const bool is_empty = node1.is_empty();

                // to reorder a node and add it to the concurrent set, it has to be:
                //   + empty or concurrent with all nodes in the existing concurrent set (mrs0)
                //   + concurrent with all nodes prior to it that haven't been processed yet (mrs1)
                if ((is_empty || h_check(mrs0, node1)) && h_check(mrs1, node1)) {
                    // add the node to the existing concurrent set (i.e. reorder it for early execution)
                    h_add(mrs0, node1);
                    res.push_back(i1);

                    // mark as used, so we skip re-processing it later
                    used[i1] = true;
                } else if (ggml_metal_node_is_mul_mat_add(node1) &&
                           h_check(mrs0, node_info{ node1.node, {} }) && h_check(mrs1, node_info{ node1.node, {} })) {
                    // the ADD is what blocks the pack (its other operand is still pending): hoist the mat-mul alone
                    // and leave the ADD (with any views) in place. the fused add saves one small op at 2-16 rows and
                    // nothing at one row, less than overlapping the mat-mul (DSV4: the shared expert's ffn_down with
                    // the routed experts). only hazards decide, so every row count gets the same order
                    node_info head = { node1.node,     {} };
                    node_info tail = { node1.fused[0], {} };

                    h_add(mrs0, head);
                    nodes.push_back(head);
                    used.push_back(true);
                    res.push_back((int) nodes.size() - 1);

                    nodes[i1] = tail;
                    h_add(mrs1, nodes[i1]);
                } else {
                    // expand the set of nodes that haven't been processed yet
                    h_add(mrs1, node1);
                }
            }

            // finalize the concurrent set and begin a new one
            ggml_mem_ranges_reset(mrs0);
        }

        // expand the concurrent set with the current node
        {
            h_add(mrs0, node0);
            res.push_back(i0);
        }
    }

    ggml_mem_ranges_free(mrs0);
    ggml_mem_ranges_free(mrs1);

    return res;
}

// the allocator frees a tensor after its last reader, and a later node of the same concurrent set can get its memory: a write to
// memory that an earlier node of the set still reads, for which the encoder has to end the set with a barrier. so keep all that the
// fused groups of a set read until its last node. this includes the results inside a group, whose memory the encoder counts as
// written. nothing of the set comes after its last group, that one keeps nothing (a group alone can still work in place)
// the sets are found like the encoder does it: in the final order, one fused group after the other
// GGML_METAL_CONCURRENCY_ALLOC_DISABLE=1 turns this off (for A/B comparisons)
static void ggml_metal_graph_optimize_add_alloc_deps(ggml_cgraph * gf, const ggml_backend_graph_optimize_params * params) {
    static const bool disabled = getenv("GGML_METAL_CONCURRENCY_ALLOC_DISABLE") != nullptr;
    if (disabled || !params) {
        return;
    }

    std::vector<int> idxs; // the computed nodes
    idxs.reserve(gf->n_nodes);
    for (int i = 0; i < gf->n_nodes; i++) {
        if (!ggml_op_is_empty(gf->nodes[i]->op)) {
            idxs.push_back(i);
        }
    }

    // the set is [beg, end), its last fused group starts at last: nothing of the set comes after that one
    const auto add_deps = [&](size_t beg, size_t last, size_t end) {
        for (size_t i = beg; i < last; i++) {
            for (ggml_tensor * src : gf->nodes[idxs[i]]->src) {
                // weights, caches and other tensors that already have memory are not freed
                if (src && !(src->view_src ? src->view_src : src)->buffer) {
                    params->add_alloc_dep(params->user_data, src, gf->nodes[idxs[end - 1]]);
                }
            }
        }
    };

    ggml_mem_ranges_t mrs = ggml_mem_ranges_init(0);

    size_t beg  = 0;
    size_t last = 0;
    for (size_t i = 0; i < idxs.size();) {
        int n_fused = 1;
        ggml_metal_fusion_next(gf, idxs.data(), (int) idxs.size(), (int) i, GGML_METAL_FUSION_STRUCTURAL, &n_fused);

        node_info group = { gf->nodes[idxs[i]], {} };
        for (int k = 1; k < n_fused; k++) {
            group.add_fused(gf->nodes[idxs[i + k]]);
        }

        if (!h_check(mrs, group)) {
            add_deps(beg, last, i);
            beg = i;
            ggml_mem_ranges_reset(mrs);
        }
        h_add(mrs, group);

        last = i;
        i += n_fused;
    }
    add_deps(beg, last, idxs.size());

    ggml_mem_ranges_free(mrs);
}

void ggml_graph_optimize(ggml_cgraph * gf, const ggml_backend_graph_optimize_params * params) {
    const int n = gf->n_nodes;

    std::vector<node_info> nodes;
    nodes.reserve(gf->n_nodes);

    // fuse nodes:
    // we don't want to make reorders that break fusing, so we first pack all fusable tensors
    //   and perform the reorder over the fused nodes. after the reorder is done, we unfuse
    //
    // the fusable sequences are declared in the fusion table (ggml-metal-fuse.cpp), so the
    // packing here is driven by the same patterns that the op encoders will later use
    for (int i = 0; i < n; i++) {
        node_info node = {
            /*.node =*/ gf->nodes[i],
            /*.fused =*/ {},
        };

        const int f = ggml_metal_fusion_max(gf, i);

        // add the fused tensors into the node info so we can unfuse them later
        for (int k = 1; k < f; k++) {
            ++i;

            // the .dst() becomes the last fused tensor
            node.add_fused(gf->nodes[i]);
        }

        nodes.push_back(std::move(node));
    }

#if 1
    // reorder to improve concurrency
    const auto order = ggml_metal_graph_optimize_reorder(nodes);
#else
    std::vector<int> order(nodes.size());
    for (size_t i = 0; i < nodes.size(); i++) {
        order[i] = i;
    }
#endif

    // unfuse
    {
        int j = 0;
        for (const auto i : order) {
            const auto & node = nodes[i];

            gf->nodes[j++] = node.node;

            for (auto * fused : node.fused) {
                gf->nodes[j++] = fused;
            }
        }
    }

    ggml_metal_graph_optimize_add_alloc_deps(gf, params);
}
