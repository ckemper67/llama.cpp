#pragma once

#include "ggml-metal-device.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ggml_metal_op * ggml_metal_op_t;

struct ggml_metal_fusion; // forward decl (ggml-metal-device.h)

ggml_metal_op_t ggml_metal_op_init(
        ggml_metal_device_t dev,
        ggml_metal_cmd_buf_t cmd_buf,
        struct ggml_cgraph * gf,
        struct ggml_metal_fusion_info * finfo,
        int  idx_start,
        int  idx_end,
        bool use_concurrency,
        bool use_capture,
        int  debug_graph);

void ggml_metal_op_free(ggml_metal_op_t ctx);

int ggml_metal_op_n_nodes(ggml_metal_op_t ctx);

// op groups encoded so far that reached a kernel (fused nodes count once; no-op views and nodes without the
// compute flag are not counted)
int ggml_metal_op_n_groups(ggml_metal_op_t ctx);

int ggml_metal_op_encode(ggml_metal_op_t ctx, int idx);

//
// GGML_METAL_OP_PROFILE (diagnostics, off by default): GPU time per op group or per concurrent segment
//
// The backend context owns the state and allocates it only when the variable is set. When it is set, each
// encoding context gets it via ggml_metal_op_set_prof, and ggml_metal_op_encode then gives every timed unit its
// own sampled encoder (see ggml_metal_encoder_init_sampled). The samples are resolved in ggml_metal_synchronize.
//

enum ggml_metal_prof_mode {
    GGML_METAL_PROF_OFF = 0,
    GGML_METAL_PROF_OPS = 1, // one timed encoder per op group (a node and the nodes fused into it)
    GGML_METAL_PROF_SEG = 2, // one timed encoder per concurrent segment (a new one only where a barrier would go)
};

// what one (start, end) timestamp pair measured
struct ggml_metal_prof_sample {
    int32_t  op;       // enum ggml_op of the first node of the op group or segment
    int32_t  type;     // enum ggml_type of its src[0] (of the node itself when it has no src[0])
    uint64_t bytes;    // ggml_nbytes(src[0]), 0 without src[0]
    int32_t  node_idx; // graph index of the first node
    int32_t  n_nodes;  // graph size    (the report groups by graph size and token count)
    int32_t  n_tokens; // token count
    uint32_t graph_id; // serial number of the graph
};

#define GGML_METAL_PROF_MAX_BUFS 8

struct ggml_metal_prof {
    int mode; // enum ggml_metal_prof_mode

    ggml_metal_fence_t       fence;                          // orders the sampled encoders
    ggml_metal_counter_buf_t bufs[GGML_METAL_PROF_MAX_BUFS]; // pair i is pair i % per_buf of bufs[i / per_buf]
    int                      per_buf;                        // pairs per buffer
    int                      cap;                            // pairs in all buffers

    // next free pair, shared by the encoder threads (__atomic builtins: this header is also compiled as C++).
    // it may run past cap: those units are encoded untimed and counted as dropped. reset by the resolve step.
    int next;

    struct ggml_metal_prof_sample * samples; // [cap]
    char                          * labels;  // [cap][label_size]
    int                             label_size;

    // the graph being encoded (set by ggml_metal_graph_compute before the encoding starts)
    int32_t  cur_n_nodes;
    int32_t  cur_n_tokens;
    uint32_t cur_graph_id;
};

// enable profiling for this encoding context (only called when GGML_METAL_OP_PROFILE is set)
void ggml_metal_op_set_prof(ggml_metal_op_t ctx, struct ggml_metal_prof * prof, ggml_metal_cmd_buf_t cmd_buf);

//
// available ops:
//

// f16 copy of a large f32 src1 for the mat-mat kernel
size_t ggml_metal_op_mul_mat_extra_src1(const struct ggml_tensor * op, const struct ggml_metal_device_props * props);

// tokens per expert
size_t ggml_metal_op_mul_mat_id_extra_tpe(const struct ggml_tensor * op);

// id map [n_tokens, n_expert]
size_t ggml_metal_op_mul_mat_id_extra_ids(const struct ggml_tensor * op);

// f16 copy of a large f32 src1 for the mat-mat kernel (with the padding that aligns it to 16 bytes)
size_t ggml_metal_op_mul_mat_id_extra_src1(const struct ggml_tensor * op, const struct ggml_metal_device_props * props);

// return true if we should use the FA vector kernel for this op
bool ggml_metal_op_flash_attn_ext_use_vec(const struct ggml_tensor * op);

size_t ggml_metal_op_flash_attn_ext_extra_pad(const struct ggml_tensor * op);
size_t ggml_metal_op_flash_attn_ext_extra_blk(const struct ggml_tensor * op);
size_t ggml_metal_op_flash_attn_ext_extra_tmp(const struct ggml_tensor * op);
size_t ggml_metal_op_flash_attn_ext_extra_kv_f16(const struct ggml_tensor * op);
size_t ggml_metal_op_flash_attn_ext_extra_idx(const struct ggml_tensor * op);
size_t ggml_metal_op_flash_attn_ext_extra_rows(const struct ggml_tensor * op);

size_t ggml_metal_op_argmax_extra(const struct ggml_tensor * op);

// return true if the top-k op uses the radix path
bool ggml_metal_op_top_k_use_radix(const struct ggml_tensor * op);

size_t ggml_metal_op_top_k_extra(const struct ggml_tensor * op);

size_t ggml_metal_op_conv_2d_extra_tmp(const struct ggml_tensor * op);

int ggml_metal_op_concat            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_repeat            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_acc               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_unary             (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_glu               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_sum               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_sum_rows          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_cumsum            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_get_rows          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_set_rows          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_diag              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_lightning_indexer (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_top_k_mask        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_dsv4_hc           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_soft_max          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_ssm_conv          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_ssm_scan          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_rwkv              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_gated_delta_net   (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_solve_tri         (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_set               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_cpy               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_pool_1d           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_pool_2d           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_fwht              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_mul_mat           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_mul_mat_id        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_add_id            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_flash_attn_ext    (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_bin               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_silu_back         (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_l2_norm           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_l2_clip           (ggml_metal_op_t ctx, int idx);
size_t ggml_metal_op_depth_attn_extra_tmp(const struct ggml_tensor * op);
int ggml_metal_op_depth_attn        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_short_conv        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_state_store  (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_moe_reduce_op     (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_loop_ctrl         (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_rel_pos_mask        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_group_norm        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_norm              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_rope              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_im2col            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_2d           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_2d_dw        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_3d           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_transpose_1d (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_transpose_2d (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_col2im_1d         (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_hc_gate_fused(ggml_metal_op_t ctx, int idx);
int ggml_metal_op_rms_norm_mul_mv_fused(ggml_metal_op_t ctx, int idx);
int ggml_metal_op_dsv4_hc_pre_norm_fused(ggml_metal_op_t ctx, int idx);
int ggml_metal_op_dsv4_comp_pool(ggml_metal_op_t ctx, int idx);
int ggml_metal_op_snake_fused       (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_upscale           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_pad               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_pad_reflect_1d    (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_roll              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_arange            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_timestep_embedding(ggml_metal_op_t ctx, int idx);
int ggml_metal_op_argmax            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_argsort           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_top_k             (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_topk_moe          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_moe_reduce        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_tri               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_opt_step_adamw    (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_opt_step_sgd      (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_count_equal       (ggml_metal_op_t ctx, int idx);

size_t ggml_metal_op_top_k_rows_extra_tmp(const struct ggml_tensor * op);
int ggml_metal_op_top_k_rows             (ggml_metal_op_t ctx, int idx);

#ifdef __cplusplus
}
#endif
