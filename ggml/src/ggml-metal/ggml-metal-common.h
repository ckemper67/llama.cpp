// helper functions for ggml-metal that are too difficult to implement in Objective-C

#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;
struct ggml_cgraph;

enum ggml_mem_range_type {
    MEM_RANGE_TYPE_SRC = 0,
    MEM_RANGE_TYPE_DST = 1,
};

// a helper object that can be used for reordering operations to improve concurrency
//
// the fundamental idea is that a set of tasks (either ggml ops, or something else) can run concurrently if they
//   don't write to a memory that is being read by another task or written to by another task in the set
//
// with this structure, we can add tasks to the set, setting memory constraints. we can also check if a new task
//   can be added to the set without violating the constraints (i.e. if it can be executed concurrently with the
//   tasks already in the set)
//
typedef struct ggml_mem_ranges * ggml_mem_ranges_t;

ggml_mem_ranges_t ggml_mem_ranges_init(int debug);
void ggml_mem_ranges_free(ggml_mem_ranges_t mrs);

// remove all ranges from the set
void ggml_mem_ranges_reset(ggml_mem_ranges_t mrs);

// add src or dst ranges to track
bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, const struct ggml_tensor * tensor);

// return false if:
// - new src range overlaps with any existing dst range
// - new dst range overlaps with any existing range (src or dst)
bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, const struct ggml_tensor * tensor);

// reorder the nodes in the graph to improve concurrency, while respecting the fusions of a device with props
//
// note: this implementation is generic and not specific to metal
//       if it proves to work well, we can start using it for other backends in the future
// params (optional): used to keep the inputs of the nodes that can run at the same time allocated until the last one of them
void ggml_graph_optimize(struct ggml_cgraph * gf, const struct ggml_backend_graph_optimize_params * params);

// mat-mat vs mat-vec dispatch; used by both supports_op and ggml_metal_op_mul_mat*
bool ggml_metal_op_mul_mat_use_fwht (const struct ggml_tensor * op, size_t max_tg_mem);
bool ggml_metal_op_mul_mat_use_mm   (const struct ggml_tensor * op, bool has_simdgroup_mm);
bool ggml_metal_op_mul_mat_id_use_mm(const struct ggml_tensor * op, bool has_simdgroup_mm);

bool ggml_metal_op_mul_mat_use_sb     (const struct ggml_tensor * op); // kernel_mul_mm_sb (small batch)

// kernel_mul_mm reads an f16 copy of a large f32 src1 (shape and device conditions only, so the extra
// memory for the copy can be sized before the tensors are allocated)
struct ggml_metal_device_props;
bool ggml_metal_op_mul_mat_use_src1_f16(const struct ggml_tensor * op, const struct ggml_metal_device_props * props);

// the same for MUL_MAT_ID: kernel_mul_mm_id reads an f16 copy of a large f32 src1
bool ggml_metal_op_mul_mat_id_use_src1_f16(const struct ggml_tensor * op, const struct ggml_metal_device_props * props);

// ... and that copy holds one row per position of the id list, in the order of the list
bool ggml_metal_op_mul_mat_id_use_src1_sorted(const struct ggml_tensor * op, const struct ggml_metal_device_props * props);
bool ggml_metal_op_mul_mat_use_mma    (const struct ggml_tensor * op);
// streams that the few-row MMA store can mix (MUL_MAT + gated DSV4_HC_PRE)
#define GGML_METAL_MMA_MIX_STREAMS 4

// the few-row MMA kernels can compute op, faster or not than the mat-vec kernels
bool ggml_metal_op_mul_mat_can_mma    (const struct ggml_tensor * op);
bool ggml_metal_op_mul_mat_use_f32_mv (const struct ggml_tensor * op);
bool ggml_metal_op_mul_mat_may_use_mma(const struct ggml_tensor * op); // graph structure only

// the few-row MMA kernel for a src0 type and rt src1 tiles: per 32-weight block (q4_0, q8_0 with one tile), q5_K, or the generic 64-weight chunk kernel
enum ggml_metal_mma_kind { GGML_METAL_MMA_KIND_BLK, GGML_METAL_MMA_KIND_Q5_K, GGML_METAL_MMA_KIND_GEN };
enum ggml_metal_mma_kind ggml_metal_mul_mv_mma_kind(enum ggml_type type, int rt);

// the src1 tiles of the few-row MMA kernels for mat-mul op: one 8-row tile, or two above 8 rows
int ggml_metal_mul_mv_mma_rt(const struct ggml_tensor * op);

// the weights of K per simdgroup step of the few-row MMA kernel for a src0 type and rt src1 tiles, 0 if none takes the type
int64_t ggml_metal_mul_mv_mma_k_step(enum ggml_type type, int rt);

#ifdef __cplusplus
}
#endif
