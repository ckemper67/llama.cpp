#include "ggml-metal-fusion.h"

#include "ggml-metal-common.h"
#include "ggml-metal-device.h"
#include "ggml-metal-impl.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

// derive the non-empty op sequence from the raw `ops_all` sequence
static std::vector<ggml_op> ggml_metal_fusion_filter_ops(const std::vector<ggml_op> & ops_all) {
    std::vector<ggml_op> ops;

    for (ggml_op op : ops_all) {
        if (!ggml_op_is_empty(op)) {
            ops.push_back(op);
        }
    }

    return ops;
}

struct ggml_metal_fusion {
    ggml_metal_fusion_id id;

    std::vector<ggml_op> ops;     // non-empty op sequence, derived from ops_all
    std::vector<ggml_op> ops_all; // full raw op sequence (may include empty RESHAPE/VIEW nodes)
    std::vector<int>     outs;    // additional fused output nodes, relative to ops

    // if unsafe: the generic chain/shape + ggml_can_fuse_subgraph checks are skipped and the
    // check callback below is the sole validator (used for patterns that are not elision chains,
    // e.g. the gdn + cache-cpy write-through fusion)
    bool unsafe;

    // extra backend constraints on top of ggml_can_fuse_subgraph
    // nodes[j] is the j-th node of the pattern; node_idxs[idx + j] is its raw graph index
    bool (*check)(const struct ggml_metal_fusion   * fusion,
                  const struct ggml_tensor * const * nodes,
                  const struct ggml_cgraph         * gf,
                  const int                        * node_idxs,
                        int                          idx,
                        ggml_metal_fusion_mode       mode);

    ggml_metal_fusion(
            ggml_metal_fusion_id id,
            const std::vector<ggml_op> & ops_all,
            const std::vector<int> & outs,
            bool unsafe,
            bool (*check)(const struct ggml_metal_fusion   * fusion,
                          const struct ggml_tensor * const * nodes,
                          const struct ggml_cgraph         * gf,
                          const int                        * node_idxs,
                                int                          idx,
                                ggml_metal_fusion_mode       mode))
        : id(id),
          ops(ggml_metal_fusion_filter_ops(ops_all)),
          ops_all(ops_all),
          outs(outs),
          unsafe(unsafe),
          check(check) {
    }
};

ggml_metal_fusion_id ggml_metal_fusion_get_id(const ggml_metal_fusion * fusion) {
    return fusion->id;
}

// ---- helpers -------------------------------------------------------------

// true if two tensors live in the same Metal buffer (in STRUCTURAL mode, only checks the backend buffer)
static bool ggml_metal_fusion_same_buffer(const ggml_tensor * a, const ggml_tensor * b, ggml_metal_fusion_mode mode) {
    if (!a || !b) {
        return false;
    }

    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    if (ba != bb) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    ggml_metal_buffer_t ca = (ggml_metal_buffer_t) ba->context;
    ggml_metal_buffer_t cb = (ggml_metal_buffer_t) bb->context;

    return ggml_metal_buffer_get_id(ca, a).metal == ggml_metal_buffer_get_id(cb, b).metal;
}

// true if the memory of two tensors overlaps in the same Metal buffer
static bool ggml_metal_fusion_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    const ggml_metal_buffer_id bid_a = ggml_metal_buffer_get_id((ggml_metal_buffer_t) ba->context, a);
    const ggml_metal_buffer_id bid_b = ggml_metal_buffer_get_id((ggml_metal_buffer_t) bb->context, b);

    if (bid_a.metal == nullptr || bid_a.metal != bid_b.metal) {
        return false;
    }

    return bid_a.offs <= bid_b.offs
        ? bid_b.offs - bid_a.offs < ggml_nbytes(a)
        : bid_a.offs - bid_b.offs < ggml_nbytes(b);
}

// true if t (contiguous) is exactly one row of the contiguous dst, in the same Metal buffer
static bool ggml_metal_fusion_is_dst_row(const ggml_tensor * dst, const ggml_tensor * t) {
    ggml_backend_buffer_t bd = dst->view_src ? dst->view_src->buffer : dst->buffer;
    ggml_backend_buffer_t bt = t->view_src   ? t->view_src->buffer   : t->buffer;

    const ggml_metal_buffer_id bid_d = ggml_metal_buffer_get_id((ggml_metal_buffer_t) bd->context, dst);
    const ggml_metal_buffer_id bid_t = ggml_metal_buffer_get_id((ggml_metal_buffer_t) bt->context, t);

    if (bid_d.metal == nullptr || bid_d.metal != bid_t.metal || bid_t.offs < bid_d.offs ||
        !ggml_is_contiguous(dst) || !ggml_is_contiguous(t) || ggml_nbytes(t) != dst->nb[1]) {
        return false;
    }

    const size_t d = bid_t.offs - bid_d.offs;

    return d % dst->nb[1] == 0 && d/dst->nb[1] < (size_t) ggml_nrows(dst);
}

// ---- pattern checks ------------------------------------------------------

// NORM/RMS_NORM + MUL + ADD: the weight/bias of each fused step must match the norm input
// width and be contiguous rows; the fused nodes stay F32 or, for RMS_NORM, BF16 with an F32
// mul weight and an F32 or BF16 add operand
static bool ggml_metal_fusion_check_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    GGML_ASSERT(fusion->ops.size() >= 2);

    // the fused kernel stores only the last node; each elided intermediate must be consumed
    // exactly once, else a second use (e.g. mul(a, a)) reads a buffer that is never written
    const int n_ops = (int) fusion->ops.size();
    for (int j = 0; j < n_ops - 1; j++) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (fusion->id == GGML_METAL_FUSION_NORM_SCALE) {
        GGML_ASSERT(fusion->ops.size() == 2);

        const ggml_tensor * scale = nodes[1];
        if (scale->op != GGML_OP_SCALE || scale->src[0] != nodes[0] || scale->src[1] ||
            scale->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    for (int j = 1; j < n_ops; j++) {
        // MUL/ADD are commutative, the previous node can be either operand
        const ggml_tensor * src = nodes[j]->src[0] == nodes[j - 1] ? nodes[j]->src[1] : nodes[j]->src[0];

        // the weight/bias must have the same row width as the norm input
        if (src->ne[0] != nodes[0]->ne[0]) {
            return false;
        }

        if (!ggml_is_contiguous_rows(src)) {
            return false;
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = nodes[0]->type;
        if (type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) {
            return false;
        }

        if (nodes[j]->op == GGML_OP_MUL) {
            if (src->type != GGML_TYPE_F32) {
                return false;
            }
        } else if (src->type != GGML_TYPE_F32 && src->type != type) {
            return false;
        }

        if (nodes[j]->type != type) {
            return false;
        }
    }

    return true;
}

// SSM_CONV + UNARY (silu)
static bool ggml_metal_fusion_check_ssm_conv_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * conv = nodes[0];
    const ggml_tensor * un   = nodes[1];

    if (conv->op != GGML_OP_SSM_CONV || un->op != GGML_OP_UNARY || un->src[0] != conv || un->src[1]) {
        return false;
    }

    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }

    if (conv->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(un)) {
        return false;
    }

    return true;
}

// a chain of element-wise F32 ops: only the last result is written. The common checks (chain, same shape, no other use of the
// results in between) are done by the caller. The conditions do not depend on the batch size.
static bool ggml_metal_fusion_check_unary_chain(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    // GGML_METAL_FUSION_UNARY_CHAIN=0 disables (A/B)
    static const bool enabled = !(getenv("GGML_METAL_FUSION_UNARY_CHAIN") && atoi(getenv("GGML_METAL_FUSION_UNARY_CHAIN")) == 0);
    if (!enabled) {
        return false;
    }

    const int n_ops = (int) fusion->ops.size();
    GGML_ASSERT(n_ops <= OP_UNARY_CHAIN_MAX);

    // the input may have gaps between its rows: it has none for a single token, so a condition on that would depend on the batch.
    // An in-place first op would write into such an input
    const ggml_tensor * src = nodes[0]->src[0];
    if (src->type != GGML_TYPE_F32 || src->nb[0] != sizeof(float) || nodes[0]->view_src) {
        return false;
    }

    for (int j = 0; j < n_ops; ++j) {
        const ggml_tensor * node = nodes[j];
        if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || node->src[1]) {
            return false;
        }
        // XIELU has parameters of its own
        if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_XIELU) {
            return false;
        }
    }

    return true;
}

// ADD x N: each ADD reads the previous ADD as src0, and all addends must share layout and buffer
static bool ggml_metal_fusion_check_add_chain(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_ASSERT(fusion->ops.size() >= 2);

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        if (nodes[j]->src[0] != nodes[j - 1]) {
            return false;
        }

        if (!ggml_are_same_layout(nodes[j]->src[1], nodes[j - 1]->src[1])) {
            return false;
        }

        if (!ggml_metal_fusion_same_buffer(nodes[j]->src[1], nodes[0]->src[1], mode)) {
            return false;
        }
    }

    return true;
}

// GATED_DELTA_NET + CPY: the trailing cpy scatters the gdn state snapshots into the recurrent
// cache, so the gdn kernel writes them straight to the cache and the cpy is elided.
// mirrors ggml_metal_op_can_fuse_gdn_cache (PR #25788). the gdn output has other consumers (the
// attn scores view), so unlike the other patterns this is not an elision chain: the structural
// checks live entirely in this callback (unsafe = true).
static bool ggml_metal_fusion_check_gdn_cache(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    // GGML_METAL_NO_GDN_FUSE=1 (measurement): disable this fusion to isolate the cost of the GDN state write-through
    static const bool no_gdn_fuse = getenv("GGML_METAL_NO_GDN_FUSE") != nullptr;
    if (no_gdn_fuse) {
        return false;
    }
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * gdn = nodes[0];
    const ggml_tensor * cpy = nodes[1];

    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const int64_t S_v      = gdn->src[2]->ne[0];
    const int64_t H        = gdn->src[2]->ne[1];
    const int64_t n_tokens = gdn->src[2]->ne[2];
    const int64_t n_seqs   = gdn->src[2]->ne[3];
    const int64_t K        = ggml_get_op_params_i32(gdn, 0);
    const size_t  tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    const int64_t D         = S_v * S_v * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    const ggml_tensor * src = cpy->src[0]; // gdn snapshot tail view
    const ggml_tensor * dst = cpy->src[1]; // cache view

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn ||
        src->view_offs != tail_off || !ggml_is_contiguous(src)) {
        return false;
    }

    const int64_t expected_ne[GGML_MAX_DIMS] = { D, n_seqs, n_written, 1 };
    if (dst->type != GGML_TYPE_F32 ||
        !std::equal(expected_ne, expected_ne + GGML_MAX_DIMS, dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != ggml_row_size(GGML_TYPE_F32, D)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // the cache must be allocated so the kernel can write straight to its buffer
        if (dst->data == nullptr) {
            return false;
        }
    }

    return true;
}

// SHORT_CONV + CONV_STATE_STORE [+ ADD of a residual]: the state goes to the cell that the past usually is a view of. In kernel_short_conv_f32 one thread
// per channel and sequence takes all the tokens that read the past and writes the state after them, so the two can share the memory.
// The decision must not depend on the token count: the fusion table feeds the allocation dependencies, and a prefill and a decode
// graph with different allocation plans make the scheduler reallocate when the batch type switches
static bool ggml_metal_fusion_check_short_conv_cache(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    static const bool enabled = !(getenv("GGML_METAL_FUSION_SHORT_CONV_CACHE") && atoi(getenv("GGML_METAL_FUSION_SHORT_CONV_CACHE")) == 0);
    if (!enabled) {
        return false;
    }

    const ggml_tensor * sc = nodes[0];
    const ggml_tensor * st = nodes[1];

    const ggml_tensor * past = sc->src[0];
    const ggml_tensor * cur  = sc->src[1];

    if (st->src[0] != past || st->src[1] != cur) {
        return false;
    }

    const ggml_tensor * out = sc;
    const ggml_tensor * res = nullptr;
    if (fusion->ops.size() == 3) {
        out = nodes[2];
        if ((out->src[0] == sc) == (out->src[1] == sc)) {
            return false;
        }
        // the sum replaces the output of the convolution: nothing else may read that
        const int outputs[] = { node_idxs[idx + 1], node_idxs[idx + 2] };
        if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 3, fusion->ops.data(), outputs, 2)) {
            return false;
        }
        res = out->src[0] == sc ? out->src[1] : out->src[0];
        if (!ggml_are_same_shape(res, sc) || res->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 ||
            res->nb[0] != sizeof(float) || out->nb[0] != sizeof(float)) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!out->data || (res && !res->data) || !st->data || !past->data || !cur->data) {
            return false;
        }
        // the same cell or apart: with a shift the state of one sequence would be the past of another
        const bool same = past->data == st->data && past->nb[1] == st->nb[1] && past->nb[2] == st->nb[2];
        if (!same && ggml_metal_fusion_overlap(past, st)) {
            return false;
        }
        // the state is written while other threads read cur and write the output
        if (ggml_metal_fusion_overlap(out, st) || ggml_metal_fusion_overlap(out, cur) || ggml_metal_fusion_overlap(out, past) ||
            ggml_metal_fusion_overlap(cur, st)) {
            return false;
        }
        for (const ggml_tensor * src : { sc->src[2], sc->src[3] }) {
            if (src && (!src->data || ggml_metal_fusion_overlap(out, src))) {
                return false;
            }
        }
        // the residual may be updated in place
        if (res && ggml_metal_fusion_overlap(res, st)) {
            return false;
        }
        if (res && !(res->data == out->data && res->nb[1] == out->nb[1]) && ggml_metal_fusion_overlap(res, out)) {
            return false;
        }
    }

    return true;
}

// MUL + SIN + SQR + MUL + ADD (snake activation)
static bool ggml_metal_fusion_check_snake(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * mul0     = nodes[0];
    const ggml_tensor * sin_node = nodes[1];
    const ggml_tensor * sqr      = nodes[2];
    const ggml_tensor * mul1     = nodes[3];
    const ggml_tensor * add      = nodes[4];

    // x carries the full activation shape, a is the broadcast operand
    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

    // mul1 reads sqr and inv_b in either operand order
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    // closure check: the trailing add reads the same x as the leading mul
    const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

    // x is in the supported whitelist and every chain intermediate shares x's type.
    // a and inv_b bind as device const float * in the kernel, so they stay F32.
    const bool types_ok =
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
        (a->type    == GGML_TYPE_F32) && (inv_b->type    == GGML_TYPE_F32) &&
        (mul0->type == x->type)       && (sin_node->type == x->type) &&
        (sqr->type  == x->type)       && (mul1->type     == x->type) &&
        (add->type  == x->type);

    // a / inv_b collapse to [1, C, 1, 1], x and add stay 2D
    const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];
    const bool dim_ok =
        (x->ne[2]     == 1) && (x->ne[3]     == 1) &&
        (add->ne[2]   == 1) && (add->ne[3]   == 1) &&
        (a->ne[2]     == 1) && (a->ne[3]     == 1) &&
        (inv_b->ne[2] == 1) && (inv_b->ne[3] == 1);

    // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
    const bool contig_ok =
        ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

    return types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x;
}


// MUL(scalar) + ADD(row vector) + SIGMOID + SCALE(+bias): the DeepSeek-V4 hyper-connection gate
// y = s*sigmoid(x*a + b) + c on the [hc, n_tokens] slices of the mixes; x rows may be strided
static bool ggml_metal_fusion_check_hc_gate(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    // GGML_METAL_FUSION_HC_GATE=0 disables (A/B)
    static const bool enabled = !(getenv("GGML_METAL_FUSION_HC_GATE") && atoi(getenv("GGML_METAL_FUSION_HC_GATE")) == 0);
    if (!enabled) {
        return false;
    }

    const ggml_tensor * mul = nodes[0];
    const ggml_tensor * add = nodes[1];
    const ggml_tensor * sig = nodes[2];
    const ggml_tensor * scl = nodes[3];

    const ggml_tensor * x = mul->src[0];
    const ggml_tensor * a = mul->src[1];
    const ggml_tensor * b = add->src[0] == mul ? add->src[1] : add->src[0];

    // ADD(mul, mul) has no separate row vector: b would be the MUL output itself, which looks like a one-row
    // vector at n_tokens == 1 and must not be fused (the same for every batch size)
    if (add->src[0] == add->src[1]) {
        return false;
    }

    return ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
        x->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
        mul->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && sig->type == GGML_TYPE_F32 && scl->type == GGML_TYPE_F32 &&
        ggml_nelements(a) == 1 && b->ne[0] == x->ne[0] && ggml_nrows(b) == 1 && ggml_is_contiguous(b) &&
        x->ne[2] == 1 && x->ne[3] == 1 && x->nb[0] == sizeof(float) &&
        ggml_are_same_shape(mul, x) && ggml_are_same_shape(add, x) && ggml_are_same_shape(sig, x) && ggml_are_same_shape(scl, x) &&
        ggml_is_contiguous(scl);
}

// DSV4_HC_PRE + RMS_NORM + MUL: the hyper-connection pre mix of the 4 streams followed by the layer norm;
// kernel_dsv4_hc_pre_rms_norm_mul_f32 runs one threadgroup per token with one float4 per thread. Not packed for
// the graph optimizer (STRUCTURAL), so the reorder is unchanged; the three nodes are adjacent there anyway
static bool ggml_metal_fusion_check_dsv4_hc_pre_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return false;
    }

    // GGML_METAL_FUSION_HC_PRE_NORM=0 disables (A/B)
    static const bool enabled = !(getenv("GGML_METAL_FUSION_HC_PRE_NORM") && atoi(getenv("GGML_METAL_FUSION_HC_PRE_NORM")) == 0);
    if (!enabled) {
        return false;
    }

    const ggml_tensor * hc   = nodes[0];
    const ggml_tensor * norm = nodes[1];
    const ggml_tensor * mul  = nodes[2];

    const ggml_tensor * x = hc->src[0];
    const ggml_tensor * w = hc->src[1];

    // the gated hc_pre (one gate per element, not one weight per stream) has no fused kernel
    if (ggml_get_op_params_i32(hc, 1) != 0) {
        return false;
    }

    if (norm->src[0] != hc || (mul->src[0] != norm && mul->src[1] != norm)) {
        return false;
    }
    const ggml_tensor * nw = mul->src[0] == norm ? mul->src[1] : mul->src[0];

    const int64_t n_embd = x->ne[0];

    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || nw->type != GGML_TYPE_F32 ||
        hc->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->ne[1] != 4 || x->ne[3] != 1 || n_embd % 4 != 0 || n_embd/4 > 1024 ||
        x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0) {
        return false;
    }
    // y is [n_embd, n_tokens]; the norm weight is one contiguous row broadcast over the tokens
    if (hc->ne[0] != n_embd || hc->ne[1] != x->ne[2] || hc->ne[2] != 1 || hc->ne[3] != 1 ||
        !ggml_are_same_shape(norm, hc) || !ggml_are_same_shape(mul, hc) ||
        nw->ne[0] != n_embd || ggml_nrows(nw) != 1 || !ggml_is_contiguous(nw) || !ggml_is_contiguous_rows(mul) ||
        mul->nb[0] != sizeof(float)) {
        return false;
    }

    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 3, fusion->ops.data(), &node_idxs[idx + 2], 1)) {
        return false;
    }

    // the output is allocated after the hc_pre weights are dead and may reuse them: fused, it must not alias any input
    return mul->data && x->data && w->data && nw->data &&
        !ggml_metal_fusion_overlap(mul, x) && !ggml_metal_fusion_overlap(mul, w) && !ggml_metal_fusion_overlap(mul, nw);
}

// TOP_K + CONT + TOP_K_MASK without score, blocks or extra: only the set of picks reaches the mask, so
// kernel_top_k_mask_select compares the scores against the k-th key instead of sorting them. The CONT is viewed
// (reshaped) by the mask, so the subgraph check is done by hand: the top-k and its copy feed only the mask.
// Not packed for the graph optimizer; the three nodes are adjacent anyway.
static bool ggml_metal_fusion_check_top_k_mask_select(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return false;
    }

    // GGML_METAL_FUSION_TOP_K_MASK=0 disables (A/B)
    static const bool enabled = !(getenv("GGML_METAL_FUSION_TOP_K_MASK") && atoi(getenv("GGML_METAL_FUSION_TOP_K_MASK")) == 0);
    if (!enabled) {
        return false;
    }

    const ggml_tensor * tk   = nodes[0];
    const ggml_tensor * cont = nodes[1];
    const ggml_tensor * tkm  = nodes[2];

    const ggml_tensor * sc   = tk->src[0];
    const ggml_tensor * mask = tkm->src[0];
    const ggml_tensor * picks = tkm->src[1];

    if (cont->src[0] != tk || picks == NULL || (picks != cont && picks->view_src != cont) ||
        tkm->src[2] != NULL || tkm->src[3] != NULL || tkm->src[4] != NULL) {
        return false;
    }
    if (sc->type != GGML_TYPE_F32 || tk->type != GGML_TYPE_I32 || cont->type != GGML_TYPE_I32 ||
        (tkm->type != GGML_TYPE_F16 && tkm->type != GGML_TYPE_F32) || mask->type != tkm->type) {
        return false;
    }
    // rows: one score row per dst row, the mask rows broadcast; no higher dims
    const int64_t nrows = tkm->ne[1];
    if (sc->ne[1] != nrows || ggml_nrows(sc) != nrows || tkm->ne[2] != 1 || tkm->ne[3] != 1 ||
        mask->ne[2] != 1 || mask->ne[3] != 1 || mask->ne[0] != tkm->ne[0] || nrows % mask->ne[1] != 0 ||
        tk->ne[1] != nrows || ggml_nelements(cont) != ggml_nelements(tk) ||
        sc->nb[0] != sizeof(float) || mask->nb[0] != ggml_type_size(mask->type) || tkm->nb[0] != ggml_type_size(tkm->type)) {
        return false;
    }

    // the top-k and its copy are used by the group only (the copy through one view)
    const int i_tk   = node_idxs[idx + 0];
    const int i_cont = node_idxs[idx + 1];
    if ((tk->flags & GGML_TENSOR_FLAG_OUTPUT) || (cont->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_node_get_use_count(gf, i_tk) != 1 || ggml_node_get_use_count(gf, i_cont) != 1) {
        return false;
    }
    if (picks != cont) {
        int i_view = -1;
        for (int i = i_cont + 1; i < node_idxs[idx + 2]; i++) {
            if (gf->nodes[i] == picks) {
                i_view = i;
            }
        }
        if (i_view < 0 || (picks->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(gf, i_view) != 1) {
            return false;
        }
    }

    // the mask is allocated after the scores are dead and may reuse them: fused, it must not alias the scores it reads
    return tkm->data && sc->data && mask->data &&
        !ggml_metal_fusion_overlap(tkm, sc) && !ggml_metal_fusion_overlap(tkm, mask);
}

// ADD + DSV4_HC_POST where the sum is the hc post's x (DSV4: ffn_out = MoE output + shared expert, then the
// layer's hyper-connection post): kernel_dsv4_hc_post_add_f32 adds the two summands itself. Not packed for the
// graph optimizer; the two nodes are adjacent anyway.
static bool ggml_metal_fusion_check_add_dsv4_hc_post(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return false;
    }

    // GGML_METAL_FUSION_ADD_HC_POST=0 disables (A/B)
    static const bool enabled = !(getenv("GGML_METAL_FUSION_ADD_HC_POST") && atoi(getenv("GGML_METAL_FUSION_ADD_HC_POST")) == 0);
    if (!enabled) {
        return false;
    }

    const ggml_tensor * add  = nodes[0];
    const ggml_tensor * post = nodes[1];

    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];

    // the sum is the post's x, used by the post only; both summands have its shape and strides
    if (post->src[0] != add || post->src[3] == NULL || add->type != GGML_TYPE_F32 ||
        a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(a, add) || !ggml_are_same_shape(b, add) ||
        a->nb[0] != add->nb[0] || a->nb[1] != add->nb[1] || b->nb[0] != add->nb[0] || b->nb[1] != add->nb[1] ||
        add->ne[2] != 1 || add->ne[3] != 1) {
        return false;
    }
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 2, fusion->ops.data(), &node_idxs[idx + 1], 1)) {
        return false;
    }

    // the post's output is allocated after the summands are dead and may reuse them. With one token, a summand
    // that is exactly one row of the output is harmless: each element is read and then overwritten by the same
    // thread. Any other overlap would race.
    if (!post->data || !a->data || !b->data) {
        return false;
    }
    const bool one = add->ne[1] == 1;
    return (!ggml_metal_fusion_overlap(post, a) || (one && ggml_metal_fusion_is_dst_row(post, a))) &&
           (!ggml_metal_fusion_overlap(post, b) || (one && ggml_metal_fusion_is_dst_row(post, b)));
}

// RMS_NORM + MUL_MAT for up to 8 rows (a decode token or a speculative verification step) with a few-row f16 matrix: the DeepSeek-V4 hyper-connection
// mixes rms_norm(flat[16384]) @ hc_fn[16384, 24]; kernel_rms_norm_mul_mv_f16_f32 splits K by 256.
// The two nodes differ in shape, so the generic element-wise chain check does not apply
// (unsafe = true) and the subgraph check runs here.
static bool ggml_metal_fusion_check_rms_norm_mul_mv(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    // not packed for the graph optimizer: as one unit the pair changed its greedy reorder elsewhere (the MoE
    // gate/up segment split in two, +16 us per layer); unpacked, the reorder is unchanged and the norm and
    // the mat-vec stay adjacent, so the encoders still fuse them
    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return false;
    }

    // GGML_METAL_FUSION_HC_MIX=0 disables (A/B)
    static const bool enabled = !(getenv("GGML_METAL_FUSION_HC_MIX") && atoi(getenv("GGML_METAL_FUSION_HC_MIX")) == 0);
    if (!enabled) {
        return false;
    }

    const ggml_tensor * norm = nodes[0];
    const ggml_tensor * mm   = nodes[1];
    const ggml_tensor * x    = norm->src[0];
    const ggml_tensor * w    = mm->src[0];

    const int64_t K = x->ne[0];

    // a weight or input scale (ggml_mul_mat_ext) is applied by the mat-mul path only
    if (ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
        return false;
    }

    return mm->src[1] == norm &&
        x->type == GGML_TYPE_F32 && norm->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F16 &&
        ggml_nrows(x) >= 1 && ggml_nrows(x) <= 8 && ggml_is_contiguous(x) && ggml_is_contiguous(norm) &&
        K % 256 == 0 && w->ne[0] == K && w->ne[1] <= 32 && w->ne[2] == 1 && w->ne[3] == 1 &&
        w->nb[0] == sizeof(ggml_fp16_t) && w->nb[1] % 8 == 0 &&
        ggml_nrows(mm) == ggml_nrows(x) && ggml_is_contiguous(mm) &&
        // the norm output is used by the mul_mat only and is not a graph output
        ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 2, fusion->ops.data(), &node_idxs[idx + 1], 1);
}

#define GGML_METAL_TOPK_MOE_MAX_EXPERTS 1024

static const std::vector<ggml_op> ops_topk_moe = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sp = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sp_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sig = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sig_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static bool ggml_metal_fusion_check_topk_moe(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_ASSERT(fusion->ops.size() >= 3);
    GGML_UNUSED(nodes);

    const int n_ops = (int) fusion->ops.size();

    bool with_norm = false;
    for (int j = 0; j < n_ops; ++j) {
        with_norm |= fusion->ops[j] == GGML_OP_SUM_ROWS;
    }
    const bool with_scale = fusion->ops[n_ops - 1] == GGML_OP_SCALE;

    // the fusion table operates on the non-empty node sequence; the raw graph also
    // contains the RESHAPE/VIEW nodes that the fused kernel elides.
    const std::vector<ggml_op> & ops_all = fusion->ops_all;

    const int raw_start = node_idxs[idx];
    int       raw_end   = node_idxs[idx + n_ops - 1];

    // the norm variant ends with a RESHAPE that the non-empty sequence filters out;
    // include it so the output use-count check sees the real final routing tensor
    if (with_norm && !with_scale) {
        if (raw_end + 1 >= gf->n_nodes) {
            return false;
        }
        const ggml_tensor * trailing_reshape = gf->nodes[raw_end + 1];
        if (trailing_reshape->op != GGML_OP_RESHAPE || trailing_reshape->src[0] != gf->nodes[raw_end]) {
            return false;
        }
        raw_end++;
    }

    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * first = gf->nodes[raw_start];
    const ggml_tensor * out   = gf->nodes[raw_end];

    // the unary chains start at the sigmoid or the softplus node and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const bool with_sp    = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS;
    const bool with_sig   = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SIGMOID;

    if (with_unary && !with_sp && !with_sig) {
        return false;
    }

    const ggml_tensor * probs;          // the scoring output
    const ggml_tensor * scores;         // the node the argsort ranks (adds the bias for the unary chains)
    const ggml_tensor * probs_reshaped;
    const ggml_tensor * argsort;
    const ggml_tensor * ids;
    const ggml_tensor * get_rows;
    const ggml_tensor * logits = first->src[0];
    int ids_off;

    if (with_unary) {
        // the softplus chains add a SQRT node, the sigmoid chains start at the sigmoid node
        const int base = with_sp ? 1 : 0;

        probs          = gf->nodes[raw_start + base + 0];
        probs_reshaped = gf->nodes[raw_start + base + 1];
        scores         = gf->nodes[raw_start + base + 2];
        argsort        = gf->nodes[raw_start + base + 3];
        ids            = gf->nodes[raw_start + base + 4];
        get_rows       = gf->nodes[raw_start + base + 5];
        ids_off        = base + 4;

        if (scores->op != GGML_OP_ADD || scores->src[0] != probs ||
            (with_sp && (probs->op != GGML_OP_SQRT || probs->src[0] != first))) {
            return false;
        }

        // the selection bias is a per-expert vector shared by all rows
        const ggml_tensor * bias = scores->src[1];
        if (bias->type != GGML_TYPE_F32 || scores->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
            bias->ne[0] != probs->ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
    } else {
        probs          = first;
        scores         = first;
        probs_reshaped = gf->nodes[raw_start + 1];
        argsort        = gf->nodes[raw_start + 2];
        ids            = gf->nodes[raw_start + 3];
        get_rows       = gf->nodes[raw_start + 4];
        ids_off        = 3;

        // the fused kernel implements plain softmax only
        float scale    = 1.0f;
        float max_bias = 0.0f;
        memcpy(&scale,    ((const int32_t *) first->op_params) + 0, sizeof(scale));
        memcpy(&max_bias, ((const int32_t *) first->op_params) + 1, sizeof(max_bias));
        if (scale != 1.0f || max_bias != 0.0f || first->src[1] || first->src[2]) {
            return false;
        }
    }

    if (logits->type != GGML_TYPE_F32 || probs->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert ||
        n_expert > GGML_METAL_TOPK_MOE_MAX_EXPERTS || n_expert_used > GGML_METAL_TOPK_MOE_MAX_EXPERTS) {
        return false;
    }

    if (logits->ne[2] != 1 || logits->ne[3] != 1 ||
        ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        out->ne[0] != 1 || out->ne[1] != n_expert_used || out->ne[2] != n_tokens || out->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(out) ||
        ids->nb[0] != ggml_type_size(GGML_TYPE_I32) ||
        ids->nb[1] != ggml_type_size(GGML_TYPE_I32) * n_expert) {
        return false;
    }

    // the top-k gathers the unbiased scores, the argsort ranks the biased ones
    if (probs_reshaped->src[0] != probs || argsort->src[0] != scores ||
        ids->src[0] != argsort || get_rows->src[0] != probs_reshaped || get_rows->src[1] != ids) {
        return false;
    }

    if (with_norm) {
        const int norm_off = with_unary ? 6 + (with_sp ? 1 : 0) : 5;

        const ggml_tensor * weights_reshaped = gf->nodes[raw_start + norm_off + 0];
        const ggml_tensor * sum_rows         = gf->nodes[raw_start + norm_off + 1];
        const ggml_tensor * denom            = gf->nodes[raw_start + norm_off + 2];
        const ggml_tensor * div              = gf->nodes[raw_start + norm_off + 3];
        const ggml_tensor * out_reshaped     = gf->nodes[raw_start + norm_off + 4];

        if (weights_reshaped->src[0] != get_rows || sum_rows->src[0] != weights_reshaped ||
            denom->src[0] != sum_rows || div->src[0] != weights_reshaped || div->src[1] != denom ||
            out_reshaped->src[0] != div) {
            return false;
        }

        // the kernel applies the sum adjustment as a lower clamp or an additive bias, never a scale
        if (denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) != 1.0f) {
            return false;
        }

        if (with_scale && out->src[0] != out_reshaped) {
            return false;
        }
    } else if (with_scale && out->src[0] != get_rows) {
        return false;
    }

    const int outputs[2] = { raw_start + ids_off, raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!logits->data || !out->data || !ids->data) {
            return false;
        }
    }

    return true;
}

#define GGML_METAL_MOE_REDUCE_MAX_EXPERTS 8

struct ggml_metal_moe_reduce_match {
    const ggml_tensor * experts;
    const ggml_tensor * weights;
    const ggml_tensor * dst;
    int node_count;
};

static bool ggml_metal_fusion_match_moe_reduce(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops_all,
        ggml_metal_moe_reduce_match * match) {
    if (match == nullptr || node_idx < 0 || node_idx + (int) ops_all.size() > gf->n_nodes) {
        return false;
    }

    const ggml_tensor * mul = gf->nodes[node_idx];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32) {
        return false;
    }

    // MUL, then one VIEW per expert, then one ADD per additional expert
    const int raw_count     = (int) ops_all.size();
    const int n_expert_used = raw_count / 2;

    if (n_expert_used < 2 || n_expert_used > GGML_METAL_MOE_REDUCE_MAX_EXPERTS ||
        raw_count != 2 * n_expert_used) {
        return false;
    }

    int n_views = 0;
    while (node_idx + 1 + n_views < gf->n_nodes &&
           gf->nodes[node_idx + 1 + n_views]->op == GGML_OP_VIEW) {
        n_views++;
    }

    if (n_views != n_expert_used) {
        return false;
    }

    for (int i = n_expert_used + 1; i < raw_count; ++i) {
        if (gf->nodes[node_idx + i]->op != GGML_OP_ADD) {
            return false;
        }
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = node_idx + i;
        if (gf->nodes[node_idx + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    const ggml_tensor * dst     = gf->nodes[node_idx + raw_count - 1];

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = experts->ne[0];
    const int64_t n_tokens = experts->ne[2];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_embd <= 0 || experts->ne[1] != n_expert_used || experts->ne[3] != 1 ||
        weights->ne[0] != 1 || weights->ne[1] != n_expert_used || weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
        dst->ne[0] != n_embd || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }

    for (int i = 1; i <= n_expert_used; ++i) {
        const ggml_tensor * view = gf->nodes[node_idx + i];
        if (view->view_src != mul || view->src[0] != mul ||
            view->view_offs != (size_t) (i - 1) * mul->nb[1] ||
            view->ne[0] != n_embd || view->ne[1] != n_tokens ||
            view->nb[1] != mul->nb[2]) {
            return false;
        }
    }

    const ggml_tensor * prev_add = nullptr;
    for (int j = 1; j < n_expert_used; ++j) {
        const ggml_tensor * add = gf->nodes[node_idx + n_expert_used + j];
        const ggml_tensor * rhs = gf->nodes[node_idx + j + 1];
        const ggml_tensor * lhs = j == 1 ? gf->nodes[node_idx + 1] : prev_add;
        if (add->src[0] != lhs || add->src[1] != rhs) {
            return false;
        }
        prev_add = add;
    }

    const int outputs[1] = { node_idx + raw_count - 1 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1)) {
        return false;
    }

    match->experts    = experts;
    match->weights    = weights;
    match->dst        = dst;
    match->node_count = raw_count;
    return true;
}

static bool ggml_metal_fusion_check_moe_reduce(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);

    ggml_metal_moe_reduce_match match;
    if (!ggml_metal_fusion_match_moe_reduce(gf, node_idxs[idx], fusion->ops_all, &match)) {
        return false;
    }

    if ((int) fusion->ops.size() != match.experts->ne[1]) {
        return false;
    }

    const int raw_end = node_idxs[idx] + match.node_count - 1;
    if (node_idxs[idx + (int) fusion->ops.size() - 1] != raw_end) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!match.experts->data || !match.weights->data || !match.dst->data) {
            return false;
        }

        // the fused kernel reads experts and weights while writing dst, so dst must not overlap either input
        if (ggml_metal_fusion_overlap(match.dst, match.experts) || ggml_metal_fusion_overlap(match.dst, match.weights)) {
            return false;
        }
    }

    return true;
}

// hyper-connections with 2 to 4 streams per element and constant weights (NemoChonk):
//   HC_WRITE_READ: s' = MUL_MAT(mix, s) + MUL_MAT(write, u), y = RMS_NORM(MUL_MAT(read, s'))*norm; s' is written too
//   HC_READ:       y = RMS_NORM(MUL_MAT(read, s))*norm
// The conditions do not depend on the number of tokens.
static bool ggml_metal_fusion_check_hc_streams(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    // GGML_METAL_FUSION_HC_STREAMS=0 disables (A/B)
    static const bool enabled = !(getenv("GGML_METAL_FUSION_HC_STREAMS") && atoi(getenv("GGML_METAL_FUSION_HC_STREAMS")) == 0);
    if (!enabled) {
        return false;
    }

    const bool has_write = fusion->id == GGML_METAL_FUSION_HC_WRITE_READ;

    const int n_ops     = (int) fusion->ops.size();
    const int raw_start = node_idxs[idx];
    const int raw_count = (int) fusion->ops_all.size();
    if (raw_start + raw_count > gf->n_nodes || node_idxs[idx + n_ops - 1] != raw_start + raw_count - 1) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
    }
    // the new streams are an output as well, the third node
    const int outputs[2] = { raw_start + raw_count - 1, raw_start + 2 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, fusion->ops_all.data(), outputs, has_write ? 2 : 1)) {
        return false;
    }

    const ggml_tensor * rd  = nodes[n_ops - 3];
    const ggml_tensor * rms = nodes[n_ops - 2];
    const ggml_tensor * mul = nodes[n_ops - 1];
    const ggml_tensor * rs  = gf->nodes[raw_start + raw_count - 3];

    // rows of ne0 values without gaps, over all other dimensions: a graph may keep the tokens in any of them, and a condition on
    // one dimension could hold for a single token only
    const auto is_f32 = [](const ggml_tensor * t, int64_t ne0, int64_t nrows) {
        return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0] == ne0 && ggml_nrows(t) == nrows;
    };

    // a weight or another constant input, not a result of the graph: for a single token, other products (such as the attention
    // over blocks of Inkling-2) have the shapes of a read as well
    const auto is_const = [](const ggml_tensor * t) {
        while (t->view_src) {
            t = t->view_src;
        }
        return t->op == GGML_OP_NONE;
    };

    const ggml_tensor * s = rd->src[1];

    const int64_t n  = s->ne[0];      // streams
    const int64_t ne = ggml_nrows(s); // elements of all tokens

    if (n < 2 || n > 4 || ggml_get_src_scale(rd, 0) || ggml_get_src_scale(rd, 1) || !is_const(rd->src[0]) ||
        !is_f32(s, n, ne) || !is_f32(rd->src[0], n, 1) || !is_f32(rd, 1, ne)) {
        return false;
    }

    const int64_t n_embd = rs->ne[0];
    const int64_t n_rows = ggml_nrows(rs);

    if (rs->src[0] != rd || rms->src[0] != rs || mul->src[0] != rms ||
        !is_f32(rs, n_embd, n_rows) || !is_f32(rms, n_embd, n_rows) || !is_f32(mul, n_embd, n_rows) ||
        !is_const(mul->src[1]) || !is_f32(mul->src[1], n_embd, 1)) {
        return false;
    }

    const ggml_tensor * u = nullptr;

    if (has_write) {
        const ggml_tensor * mix = nodes[0];
        const ggml_tensor * upd = nodes[1];
        const ggml_tensor * add = nodes[2];

        if (s != add || add->src[0] != mix || add->src[1] != upd || !ggml_are_same_shape(mix, upd) ||
            ggml_get_src_scale(mix, 0) || ggml_get_src_scale(mix, 1) || ggml_get_src_scale(upd, 0) || ggml_get_src_scale(upd, 1)) {
            return false;
        }

        s = mix->src[1];
        u = upd->src[1];

        if (!is_const(mix->src[0]) || !is_const(upd->src[0]) ||
            !is_f32(mix->src[0], n, n) || !is_f32(s, n, ne) || !is_f32(upd->src[0], 1, n) || !is_f32(u, 1, ne)) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // the inputs are still read while the outputs are written
        const ggml_tensor * outs[2] = { mul, has_write ? nodes[2] : nullptr };
        const ggml_tensor * srcs[3] = { s, mul->src[1], u };

        for (const ggml_tensor * out : outs) {
            for (const ggml_tensor * src : srcs) {
                if (out && src && (!out->data || !src->data || ggml_metal_fusion_overlap(out, src))) {
                    return false;
                }
            }
        }
        if (has_write && ggml_metal_fusion_overlap(outs[0], outs[1])) {
            return false;
        }
    }

    return true;
}

// concat(state, transpose(reshape(concat(concat(a, b), c)))): the convolution input of a gated delta net. The copies in between
// have no other use and are skipped. The conditions do not depend on the number of tokens.
static bool ggml_metal_fusion_check_concat_conv(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    // GGML_METAL_FUSION_CONCAT_CONV=0 disables (A/B)
    static const bool enabled = !(getenv("GGML_METAL_FUSION_CONCAT_CONV") && atoi(getenv("GGML_METAL_FUSION_CONCAT_CONV")) == 0);
    if (!enabled) {
        return false;
    }

    const int raw_start = node_idxs[idx];
    const int raw_count = (int) fusion->ops_all.size();
    if (raw_start + raw_count > gf->n_nodes || node_idxs[idx + 2] != raw_start + raw_count - 1) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
    }
    const int outputs[1] = { raw_start + raw_count - 1 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, fusion->ops_all.data(), outputs, 1)) {
        return false;
    }

    const ggml_tensor * ab  = nodes[0];
    const ggml_tensor * abc = nodes[1];
    const ggml_tensor * rs  = gf->nodes[raw_start + 2];
    const ggml_tensor * tr  = gf->nodes[raw_start + 3];
    const ggml_tensor * dst = nodes[2];

    if (abc->src[0] != ab || rs->src[0] != abc || tr->src[0] != rs || dst->src[1] != tr) {
        return false;
    }

    const ggml_tensor * state = dst->src[0];
    const ggml_tensor * parts[3] = { ab->src[0], ab->src[1], abc->src[1] };

    if (ggml_get_op_params_i32(ab, 0) != 0 || ggml_get_op_params_i32(abc, 0) != 0 || ggml_get_op_params_i32(dst, 0) != 0) {
        return false;
    }

    // [channels, tokens*seqs] -> [channels, tokens, seqs] -> [tokens, channels, seqs]
    // (the tokens and sequences may be in any dimension of the parts)
    if (!ggml_is_contiguous(abc) || rs->ne[0] != abc->ne[0] || rs->ne[3] != 1 ||
        tr->ne[0] != rs->ne[1] || tr->ne[1] != rs->ne[0] || tr->ne[2] != rs->ne[2]) {
        return false;
    }

    if (dst->type != GGML_TYPE_F32 || state->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) || state->nb[0] != sizeof(float)) {
        return false;
    }

    for (const ggml_tensor * part : parts) {
        if (part->type != GGML_TYPE_F32 || !ggml_is_contiguous(part)) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // the inputs are still read while dst is written
        if (!dst->data || !state->data || ggml_metal_fusion_overlap(dst, state)) {
            return false;
        }
        for (const ggml_tensor * part : parts) {
            if (!part->data || ggml_metal_fusion_overlap(dst, part)) {
                return false;
            }
        }
    }

    return true;
}

// true if t is or views a tensor in a buffer marked as weights, such as a bias; the model loader marks its buffers before
// any graph is optimized, and tensors in unmarked or not yet allocated buffers count as non-weights in both phases
static bool ggml_metal_tensor_is_weight(const struct ggml_tensor * t) {
    const ggml_tensor * base = t->view_src != NULL ? t->view_src : t;

    return base->buffer != NULL && ggml_backend_buffer_get_usage(base->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_operand(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    if (add->op != GGML_OP_ADD || (add->src[0] == mm) == (add->src[1] == mm)) {
        return NULL;
    }

    const ggml_tensor * other = add->src[0] == mm ? add->src[1] : add->src[0];

    const bool ok = other->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && !ggml_metal_tensor_is_weight(other);

    return ok ? other : NULL;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_residual(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    const ggml_tensor * res = ggml_metal_mul_mat_add_operand(mm, add);

    const bool ok = res != NULL && ggml_are_same_shape(res, mm) &&
        ggml_is_contiguous(res) && ggml_is_contiguous(mm) && ggml_is_contiguous(add);

    return ok ? res : NULL;
}

// MUL_MAT + ADD of an f32 non-weight: the reorder packs it without reading row counts, so ubatch sizes share one order;
// the encoder fuses only a same-shape residual in the few-row MMA store, which the sum may overlap only in place
static bool ggml_metal_fusion_check_mul_mat_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(fusion);

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * add = nodes[1];

    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }

    if (ggml_metal_mul_mat_add_operand(mm, add) == nullptr ||
        !ggml_metal_op_mul_mat_may_use_mma(mm)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    const ggml_tensor * res = ggml_metal_mul_mat_add_residual(mm, add);

    if (res == nullptr || !ggml_metal_op_mul_mat_use_mma(mm)) {
        return false;
    }

    return !ggml_metal_fusion_overlap(add, mm->src[0]) && !ggml_metal_fusion_overlap(add, mm->src[1]) &&
        (add->data == res->data || !ggml_metal_fusion_overlap(add, res));
}

// MUL_MAT + SCALE + UNARY(SILU) for up to 16 rows, e.g. the down projection of the Qwen4 hyper-connection gate: the SILU
// reads the SCALE or a view of the first outputs of each row, the rest (the injection gate) is read later. The few-row
// MMA store writes the whole SCALE and the SILU, so only the mat-mul's own output is elided and must have no other use.
// One dispatch in place of three dependent ones. Not packed for the graph optimizer (STRUCTURAL).
static bool ggml_metal_fusion_check_mul_mat_scale_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return false;
    }

    // GGML_METAL_FUSION_MUL_MAT_SCALE_SILU=0 disables (A/B)
    static const bool enabled = !(getenv("GGML_METAL_FUSION_MUL_MAT_SCALE_SILU") && atoi(getenv("GGML_METAL_FUSION_MUL_MAT_SCALE_SILU")) == 0);
    if (!enabled) {
        return false;
    }

    const ggml_tensor * mm   = nodes[0];
    const ggml_tensor * scl  = nodes[1];
    const ggml_tensor * silu = nodes[2];
    const ggml_tensor * v    = silu->src[0];

    if (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || scl->src[0] != mm || ggml_get_op_params_f32(scl, 1) != 0.0f ||
        ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
        return false;
    }

    if (mm->type != GGML_TYPE_F32 || scl->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 ||
        mm->ne[2] != 1 || mm->ne[3] != 1 || !ggml_is_contiguous(scl) || !ggml_is_contiguous(silu)) {
        return false;
    }

    // the SILU input: the SCALE itself, or a view of the start of each of its rows
    if (v != scl && (v->view_src != scl || v->view_offs != 0)) {
        return false;
    }
    if (v->ne[0] > scl->ne[0] || v->ne[1] != scl->ne[1] || v->ne[2] != 1 || v->ne[3] != 1 ||
        v->nb[0] != scl->nb[0] || (v->ne[1] > 1 && v->nb[1] != scl->nb[1])) {
        return false;
    }

    if ((mm->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(gf, node_idxs[idx]) != 1) {
        return false;
    }

    if (!ggml_metal_op_mul_mat_can_mma(mm)) {
        return false;
    }

    // written while the mat-mul still reads its inputs
    return scl->data && silu->data && mm->src[0]->data && mm->src[1]->data && !ggml_metal_fusion_overlap(scl, silu) &&
        !ggml_metal_fusion_overlap(scl,  mm->src[0]) && !ggml_metal_fusion_overlap(scl,  mm->src[1]) &&
        !ggml_metal_fusion_overlap(silu, mm->src[0]) && !ggml_metal_fusion_overlap(silu, mm->src[1]);
}

// MUL_MAT + gated DSV4_HC_PRE: the mat-mul makes the gates of the 4 hyper-connection streams, the op mixes the streams with
// them. The few-row MMA store has the gates of all streams for the same 8 outputs and writes the mix; the gates are elided and
// must have no other use. One dispatch in place of two dependent ones. Not packed for the graph optimizer (STRUCTURAL).
static bool ggml_metal_fusion_check_mul_mat_hc_pre(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return false;
    }

    // GGML_METAL_FUSION_MUL_MAT_HC_PRE=0 disables (A/B)
    static const bool enabled = !(getenv("GGML_METAL_FUSION_MUL_MAT_HC_PRE") && atoi(getenv("GGML_METAL_FUSION_MUL_MAT_HC_PRE")) == 0);
    if (!enabled) {
        return false;
    }

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * mix = nodes[1];
    const ggml_tensor * x   = mix->src[0];
    const ggml_tensor * g   = mix->src[1];

    const int64_t n_embd = x->ne[0];

    if (ggml_get_op_params_i32(mix, 1) == 0 || ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
        return false;
    }

    // the gates are a view of the whole mat-mul result
    if (g->view_src != mm || g->view_offs != 0 || !ggml_is_contiguous(g) || !ggml_is_contiguous(mm) ||
        ggml_nelements(g) != ggml_nelements(mm) || mm->ne[2] != 1 || mm->ne[3] != 1) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 || mix->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(mix) || x->ne[3] != 1 || !ggml_are_same_shape(x, g) ||
        x->ne[1] != GGML_METAL_MMA_MIX_STREAMS || n_embd % 8 != 0 ||
        mm->ne[0] != n_embd*x->ne[1] || mm->ne[1] != x->ne[2]) {
        return false;
    }

    // the gates are used by that view only, and the view by the mix only
    const int i_mm = node_idxs[idx + 0];
    if ((mm->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(gf, i_mm) != 1) {
        return false;
    }
    int i_view = -1;
    for (int i = i_mm + 1; i < node_idxs[idx + 1]; i++) {
        if (gf->nodes[i] == g) {
            i_view = i;
        }
    }
    if (i_view < 0 || (g->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(gf, i_view) != 1) {
        return false;
    }

    // written while the inputs are still read; the mix op itself may run in place, the fused kernel may not
    return ggml_metal_op_mul_mat_can_mma(mm) && mix->data && x->data && mm->src[0]->data && mm->src[1]->data &&
        !ggml_metal_fusion_overlap(mix, x) && !ggml_metal_fusion_overlap(mix, mm->src[0]) && !ggml_metal_fusion_overlap(mix, mm->src[1]);
}

// MUL_MAT + CONT where the CONT copies a view of the mat-mul that has the mat-mul's own memory layout (DSV4 decode:
// the permute of attn_wo_a moves a size-1 dimension): the mat-vec writes straight into the CONT's buffer. The graph
// keeps the CONT, so every batch size has the same nodes and allocation; only the encoder skips the copy. The view
// sits between the two nodes, so the use counts are checked here; the CONT must not alias the mat-mul's inputs.
// Not packed for the graph optimizer.
static bool ggml_metal_fusion_check_mul_mat_cont(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return false;
    }

    // GGML_METAL_FUSION_MUL_MAT_CONT=0 disables (A/B)
    static const bool enabled = !(getenv("GGML_METAL_FUSION_MUL_MAT_CONT") && atoi(getenv("GGML_METAL_FUSION_MUL_MAT_CONT")) == 0);
    if (!enabled) {
        return false;
    }

    const ggml_tensor * mm   = nodes[0];
    const ggml_tensor * cont = nodes[1];
    const ggml_tensor * v    = cont->src[0];

    // a weight scale is applied to the mat-mul's dst by a separate pass after the kernel (ggml_metal_op_mul_mat_scale)
    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }

    // the CONT reads a view of the whole mat-mul result that is laid out like it
    if (v == mm || v->view_src != mm || v->view_offs != 0 || !ggml_is_contiguous(v) || !ggml_is_contiguous(mm) ||
        !ggml_is_contiguous(cont) || ggml_nelements(v) != ggml_nelements(mm) || ggml_nelements(cont) != ggml_nelements(mm) ||
        mm->type != GGML_TYPE_F32 || cont->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32) {
        return false;
    }

    // the mat-mul result is used by that view only, and the view by the CONT only
    const int i_mm = node_idxs[idx + 0];
    if ((mm->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(gf, i_mm) != 1) {
        return false;
    }
    int i_view = -1;
    for (int i = i_mm + 1; i < node_idxs[idx + 1]; i++) {
        if (gf->nodes[i] == v) {
            i_view = i;
        }
    }

    if (i_view < 0 || (v->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(gf, i_view) != 1) {
        return false;
    }

    // the CONT is allocated after the mat-mul's inputs are dead, so its buffer can be one of them: fused, the
    // mat-vec would overwrite what it reads
    return cont->data && mm->src[1]->data &&
        !ggml_metal_fusion_overlap(cont, mm->src[0]) && !ggml_metal_fusion_overlap(cont, mm->src[1]);
}

// MUL_MAT x N (N in [2, GGML_METAL_MUL_MV_MULTI_MAX]) consecutive mat-vecs that read the same f32 src1 (e.g. the Q, K, V
// projections of one token): one dispatch of kernel_mul_mv_multi_t_t_4, which reads src1 row 0 once per threadgroup and
// writes every output. Only what the kernel handles qualifies:
//  - src1: F32, contiguous, one row (n = 1) and no batch (ne2 = ne3 = 1); STRUCTURAL mode (graph reorder, allocation
//    dependencies) accepts any row count so that every batch size gets the same order, FULL mode (encoder) only n = 1
//  - src0 of every node: the same type, F32, F16 or BF16 (no quantized types), the same ne00 >= 128 with ne00 % 4 == 0,
//    contiguous 16-byte aligned rows (nb0 = type size, nb1 % 4 elements, view offset % 16), ne2 = ne3 = 1 (no broadcast),
//    not transposed and not computed by another node of the group
//  - every node: plain MUL_MAT (no weight scale or other extra sources, no Hadamard hint), F32 contiguous dst
//  - FULL mode: no output overlaps another output, src1 or a weight
// OPT-IN: GGML_METAL_MUL_MV_MULTI=1 (read once) turns the fusion on, it is off by default. No gain was measured on
// Inkling-2 or on a small F16 model, so it is kept for investigation, not run for everyone.
static bool ggml_metal_fusion_check_mul_mat_multi(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    static const bool enabled = getenv("GGML_METAL_MUL_MV_MULTI") && atoi(getenv("GGML_METAL_MUL_MV_MULTI")) == 1;
    if (!enabled) {
        return false;
    }

    const int n_ops = (int) fusion->ops.size();
    if (n_ops < 2 || n_ops > GGML_METAL_MUL_MV_MULTI_MAX) {
        return false;
    }

    const ggml_tensor * src1 = nodes[0]->src[1];
    if (!src1 || src1->type != GGML_TYPE_F32 || src1->ne[2] != 1 || src1->ne[3] != 1 || !ggml_is_contiguous(src1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL && src1->ne[1] != 1) {
        return false;
    }

    const ggml_type tsrc0 = nodes[0]->src[0]->type;
    if (tsrc0 != GGML_TYPE_BF16 && tsrc0 != GGML_TYPE_F16 && tsrc0 != GGML_TYPE_F32) {
        return false;
    }

    const int64_t ne00 = nodes[0]->src[0]->ne[0];
    if (ne00 < 128 || ne00 % 4 != 0 || ne00 > INT32_MAX) {
        return false;
    }

    const size_t el_sz = ggml_type_size(tsrc0);
    for (int j = 0; j < n_ops; ++j) {
        const ggml_tensor * mm = nodes[j];
        const ggml_tensor * w  = mm->src[0];
        if (mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 || mm->src[1] != src1 || w == nullptr) {
            return false;
        }
        for (int s = 2; s < GGML_MAX_SRC; ++s) {
            if (mm->src[s] != nullptr) {
                return false;
            }
        }
        if (ggml_get_src_scale(mm, 0) != nullptr || ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
            return false;
        }
        if (w->type != tsrc0 || w->ne[0] != ne00 || w->ne[1] <= 0 || w->ne[1] > INT32_MAX || w->ne[2] != 1 || w->ne[3] != 1) {
            return false;
        }
        if (ggml_is_transposed(w) || w->nb[0] != el_sz || w->nb[1] % (4*el_sz) != 0 || (w->view_src && w->view_offs % 16 != 0)) {
            return false;
        }
        for (int k = 0; k < n_ops; ++k) {
            for (const ggml_tensor * v = w; v; v = v->view_src) {
                if (v == nodes[k]) {
                    return false;
                }
            }
        }
        if (!ggml_is_contiguous(mm) || mm->ne[0] != w->ne[1] || mm->ne[1] != src1->ne[1] || mm->ne[2] != 1 || mm->ne[3] != 1) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!src1->data) {
            return false;
        }
        for (int a = 0; a < n_ops; ++a) {
            if (!nodes[a]->data || !nodes[a]->src[0]->data) {
                return false;
            }
        }
        for (int a = 0; a < n_ops; ++a) {
            if (ggml_metal_fusion_overlap(nodes[a], src1)) {
                return false;
            }
            for (int b = 0; b < n_ops; ++b) {
                if ((b > a && ggml_metal_fusion_overlap(nodes[a], nodes[b])) ||
                    ggml_metal_fusion_overlap(nodes[a], nodes[b]->src[0])) {
                    return false;
                }
            }
        }
    }

    return true;
}

// ---- patterns ------------------------------------------------------------

static const std::vector<ggml_op> ops_norm_mul         = { GGML_OP_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_add     = { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_norm_scale       = { GGML_OP_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_rms_norm_mul     = { GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_mul_add = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_rms_norm_scale   = { GGML_OP_RMS_NORM, GGML_OP_SCALE };

static const std::vector<ggml_op> ops_add_2 = { GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_3 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_4 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_5 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_6 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_7 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_snake = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_hc_gate = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_dsv4_hc_pre_norm = { GGML_OP_DSV4_HC_PRE, GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_top_k_mask_select = { GGML_OP_TOP_K, GGML_OP_CONT, GGML_OP_TOP_K_MASK };
static const std::vector<ggml_op> ops_add_dsv4_hc_post = { GGML_OP_ADD, GGML_OP_DSV4_HC_POST };
static const std::vector<ggml_op> ops_rms_norm_mul_mv = { GGML_OP_RMS_NORM, GGML_OP_MUL_MAT };

static const std::vector<ggml_op> ops_gdn_cache = { GGML_OP_GATED_DELTA_NET, GGML_OP_CPY };

static const std::vector<ggml_op> ops_ssm_conv_silu    = { GGML_OP_SSM_CONV, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_short_conv_cache = { GGML_OP_SHORT_CONV, GGML_OP_CONV_STATE_STORE };
static const std::vector<ggml_op> ops_short_conv_cache_add = { GGML_OP_SHORT_CONV, GGML_OP_CONV_STATE_STORE, GGML_OP_ADD };

static const std::vector<ggml_op> ops_moe_reduce_2 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_3 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_4 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_5 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_6 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_7 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_8 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};

static const std::vector<ggml_op> ops_hc_write_read = {
    GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_MUL
};
static const std::vector<ggml_op> ops_hc_read = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_MUL };

static const std::vector<ggml_op> ops_concat_conv = { GGML_OP_CONCAT, GGML_OP_CONCAT, GGML_OP_RESHAPE, GGML_OP_TRANSPOSE, GGML_OP_CONCAT };

// relu(limit*tanh(x/limit))^2 (NemoChonk), the soft limit alone, and relu(x)^2 and the like
static const std::vector<ggml_op> ops_unary_chain_5 = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR };
static const std::vector<ggml_op> ops_unary_chain_4 = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_unary_chain_3 = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_unary_chain_2 = { GGML_OP_UNARY, GGML_OP_SQR };

static const std::vector<ggml_op> ops_mul_mat_add  = { GGML_OP_MUL_MAT, GGML_OP_ADD };
static const std::vector<ggml_op> ops_mul_mat_hc_pre = { GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE };
static const std::vector<ggml_op> ops_mul_mat_scale_silu = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_mul_mat_cont = { GGML_OP_MUL_MAT, GGML_OP_CONT };

static const std::vector<ggml_op> ops_mul_mat_multi_2 = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_mul_mat_multi_3 = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_mul_mat_multi_4 = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_mul_mat_multi_5 = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_mul_mat_multi_6 = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };

static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {
    { GGML_METAL_FUSION_NORM_MUL,     ops_norm_mul,         {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_norm_mul_add,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_norm_scale,       {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL,     ops_rms_norm_mul,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_rms_norm_mul_add, {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_rms_norm_scale,   {}, false, ggml_metal_fusion_check_norm },

    { GGML_METAL_FUSION_HC_WRITE_READ, ops_hc_write_read, {2}, true, ggml_metal_fusion_check_hc_streams },
    { GGML_METAL_FUSION_HC_READ,       ops_hc_read,       {},  true, ggml_metal_fusion_check_hc_streams },

    { GGML_METAL_FUSION_CONCAT_CONV, ops_concat_conv, {}, true, ggml_metal_fusion_check_concat_conv },

    { GGML_METAL_FUSION_UNARY_CHAIN, ops_unary_chain_2, {}, false, ggml_metal_fusion_check_unary_chain },
    { GGML_METAL_FUSION_UNARY_CHAIN, ops_unary_chain_3, {}, false, ggml_metal_fusion_check_unary_chain },
    { GGML_METAL_FUSION_UNARY_CHAIN, ops_unary_chain_4, {}, false, ggml_metal_fusion_check_unary_chain },
    { GGML_METAL_FUSION_UNARY_CHAIN, ops_unary_chain_5, {}, false, ggml_metal_fusion_check_unary_chain },

    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_2, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_3, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_4, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_5, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_6, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_7, {}, false, ggml_metal_fusion_check_add_chain },

    { GGML_METAL_FUSION_SNAKE, ops_snake, {}, false, ggml_metal_fusion_check_snake },

    { GGML_METAL_FUSION_HC_GATE, ops_hc_gate, {}, false, ggml_metal_fusion_check_hc_gate },
    { GGML_METAL_FUSION_RMS_NORM_MUL_MV, ops_rms_norm_mul_mv, {}, true, ggml_metal_fusion_check_rms_norm_mul_mv },
    { GGML_METAL_FUSION_DSV4_HC_PRE_NORM, ops_dsv4_hc_pre_norm, {}, true, ggml_metal_fusion_check_dsv4_hc_pre_norm },
    { GGML_METAL_FUSION_TOP_K_MASK_SELECT, ops_top_k_mask_select, {}, true, ggml_metal_fusion_check_top_k_mask_select },
    { GGML_METAL_FUSION_ADD_DSV4_HC_POST, ops_add_dsv4_hc_post, {}, true, ggml_metal_fusion_check_add_dsv4_hc_post },

    { GGML_METAL_FUSION_GDN_CACHE, ops_gdn_cache, {}, true, ggml_metal_fusion_check_gdn_cache },

    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe,                     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_scale,               {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm,                {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale,          {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_bias,           {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale_bias,     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp,                  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_scale,            {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm,             {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale,       {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_bias,        {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale_bias,  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig,                 {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_scale,           {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm,            {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale,      {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_bias,       {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale_bias, {2}, true, ggml_metal_fusion_check_topk_moe },

    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_2, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_3, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_4, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_5, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_6, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_7, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_8, {}, true, ggml_metal_fusion_check_moe_reduce },

    { GGML_METAL_FUSION_SSM_CONV_SILU,    ops_ssm_conv_silu,    {},  false, ggml_metal_fusion_check_ssm_conv_silu },
    { GGML_METAL_FUSION_SHORT_CONV_CACHE, ops_short_conv_cache_add, {1}, true,  ggml_metal_fusion_check_short_conv_cache },
    { GGML_METAL_FUSION_SHORT_CONV_CACHE, ops_short_conv_cache, {0}, true,  ggml_metal_fusion_check_short_conv_cache },

    { GGML_METAL_FUSION_MUL_MAT_ADD,  ops_mul_mat_add,  {}, false, ggml_metal_fusion_check_mul_mat_add },
    { GGML_METAL_FUSION_MUL_MAT_CONT, ops_mul_mat_cont, {}, true,  ggml_metal_fusion_check_mul_mat_cont },
    { GGML_METAL_FUSION_MUL_MAT_HC_PRE, ops_mul_mat_hc_pre, {}, true, ggml_metal_fusion_check_mul_mat_hc_pre },
    { GGML_METAL_FUSION_MUL_MAT_SCALE_SILU, ops_mul_mat_scale_silu, {1}, true, ggml_metal_fusion_check_mul_mat_scale_silu },

    // the mat-vecs are independent (not a chain) and every node is an output: unsafe, the check is the sole validator
    { GGML_METAL_FUSION_MUL_MAT_MULTI, ops_mul_mat_multi_2, {}, true, ggml_metal_fusion_check_mul_mat_multi },
    { GGML_METAL_FUSION_MUL_MAT_MULTI, ops_mul_mat_multi_3, {}, true, ggml_metal_fusion_check_mul_mat_multi },
    { GGML_METAL_FUSION_MUL_MAT_MULTI, ops_mul_mat_multi_4, {}, true, ggml_metal_fusion_check_mul_mat_multi },
    { GGML_METAL_FUSION_MUL_MAT_MULTI, ops_mul_mat_multi_5, {}, true, ggml_metal_fusion_check_mul_mat_multi },
    { GGML_METAL_FUSION_MUL_MAT_MULTI, ops_mul_mat_multi_6, {}, true, ggml_metal_fusion_check_mul_mat_multi },
};

// ---- alloc deps -----------------------------------------------------------

static bool ggml_metal_fusion_match_raw_pattern(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops) {
    if (node_idx < 0 || node_idx + (int) ops.size() > gf->n_nodes) {
        return false;
    }

    for (int i = 0; i < (int) ops.size(); ++i) {
        if (gf->nodes[node_idx + i]->op != ops[i]) {
            return false;
        }
    }

    return true;
}

static void ggml_metal_fusion_add_pattern_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf,
        const ggml_metal_fusion * fusion,
        int node_idx) {
    const int last_node = node_idx + (int) fusion->ops_all.size() - 1;

    // keep all external inputs alive until the fused output
    std::set<ggml_tensor *> seen;
    for (int j = 0; j < (int) fusion->ops_all.size(); ++j) {
        ggml_tensor * node = gf->nodes[node_idx + j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = node->src[s];
            if (src && seen.insert(src).second) {
                add_alloc_dep(user_data, src, gf->nodes[last_node]);
            }
        }
        seen.insert(node);
    }

    // the fused kernel writes the additional outputs together with the last node, so keep them allocated until then
    // (an output read only inside the group would otherwise be freed early); outs index the non-empty ops
    for (int out_off : fusion->outs) {
        int n_ops = 0;
        for (int j = 0; j < (int) fusion->ops_all.size(); ++j) {
            if (ggml_op_is_empty(fusion->ops_all[j])) {
                continue;
            }
            if (n_ops++ == out_off) {
                add_alloc_dep(user_data, gf->nodes[node_idx + j], gf->nodes[last_node]);
                break;
            }
        }
    }
}

void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_metal_fusion * best = nullptr;
        int best_raw = 0;

        for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
            const int n_raw = (int) fusion.ops_all.size();
            if (n_raw <= best_raw) {
                continue;
            }
            if (!ggml_metal_fusion_match_raw_pattern(gf, i, fusion.ops_all)) {
                continue;
            }
            // common op sequences match the raw pattern: only keep the inputs alive for those the fusion can take
            if (fusion.id == GGML_METAL_FUSION_MUL_MAT_MULTI ||
                fusion.id == GGML_METAL_FUSION_HC_WRITE_READ ||
                fusion.id == GGML_METAL_FUSION_HC_READ) {
                // the checks see the nodes without the views
                const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];
                int raw_idxs[GGML_METAL_FUSION_MAX];
                int n_nodes = 0;
                for (int j = 0; j < n_raw; ++j) {
                    if (ggml_op_is_empty(fusion.ops_all[j])) {
                        continue;
                    }
                    nodes[n_nodes]    = gf->nodes[i + j];
                    raw_idxs[n_nodes] = i + j;
                    n_nodes++;
                }
                if (!fusion.check(&fusion, nodes, gf, raw_idxs, 0, GGML_METAL_FUSION_STRUCTURAL)) {
                    continue;
                }
            }
            best = &fusion;
            best_raw = n_raw;
        }

        if (best) {
            ggml_metal_fusion_add_pattern_alloc_deps(user_data, add_alloc_dep, gf, best, i);
            i += best_raw - 1;
        }
    }
}

// ---- shared fusion info ---------------------------------------------------

static std::string ggml_metal_fusion_label(const ggml_metal_fusion * fusion) {
    GGML_ASSERT(fusion != nullptr);

    std::string label;
    for (int j = 0; j < (int) fusion->ops.size(); j++) {
        if (j > 0) {
            label += '+';
        }
        label += ggml_op_name(fusion->ops[j]);
    }
    return label;
}

struct ggml_metal_fusion_info {
    std::vector<std::string> labels;
    std::vector<uint64_t>    counts;
    bool enabled;
    bool stats;
    bool labels_set;
    int  debug;
};

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug) {
    ggml_metal_fusion_info * finfo = new ggml_metal_fusion_info;
    finfo->enabled    = enabled;
    finfo->stats      = debug > 0;
    finfo->labels_set = false;
    finfo->debug      = debug;

    if (finfo->stats) {
        ggml_metal_fusion_info_labels_init(finfo);
    }

    return finfo;
}

void ggml_metal_fusion_info_free(ggml_metal_fusion_info * finfo) {
    delete finfo;
}

bool ggml_metal_fusion_info_enabled(const ggml_metal_fusion_info * finfo) {
    return finfo->enabled;
}

bool ggml_metal_fusion_info_stats(const ggml_metal_fusion_info * finfo) {
    return finfo->stats;
}

int ggml_metal_fusion_info_debug(const ggml_metal_fusion_info * finfo) {
    return finfo->debug;
}

int ggml_metal_fusion_info_n_fusions(const ggml_metal_fusion_info * finfo) {
    return (int) finfo->labels.size();
}

const char * ggml_metal_fusion_info_label(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->labels.size());
    return finfo->labels[idx].c_str();
}

uint64_t ggml_metal_fusion_info_count(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->counts.size());
    return finfo->counts[idx];
}

void ggml_metal_fusion_info_count_fusion(ggml_metal_fusion_info * finfo, const ggml_metal_fusion * fusion) {
    if (!finfo->stats || fusion == nullptr) {
        return;
    }

    const ptrdiff_t idx = fusion - ggml_metal_fusions.data();
    if (idx >= 0 && idx < (ptrdiff_t) finfo->counts.size()) {
        finfo->counts[idx]++;
    }
}

void ggml_metal_fusion_info_set_enabled(ggml_metal_fusion_info * finfo, bool enabled) {
    finfo->enabled = enabled;
}

void ggml_metal_fusion_info_labels_init(ggml_metal_fusion_info * finfo) {
    if (finfo->labels_set) {
        return;
    }

    finfo->labels.clear();
    finfo->counts.assign(ggml_metal_fusions.size(), 0);
    finfo->labels.reserve(ggml_metal_fusions.size());

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        finfo->labels.emplace_back(ggml_metal_fusion_label(&fusion));
    }

    finfo->labels_set = true;
}

void ggml_metal_fusion_info_stats_init(ggml_metal_fusion_info * finfo) {
    finfo->stats = true;
    ggml_metal_fusion_info_labels_init(finfo);
}

void ggml_metal_fusion_info_stats_reset(ggml_metal_fusion_info * finfo) {
    std::fill(finfo->counts.begin(), finfo->counts.end(), 0);
}

int ggml_metal_fusion_info_stats_get(const ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n) {
    const int n_fusions = (int) finfo->labels.size();

    if (labels == nullptr) {
        return n_fusions;
    }

    const int n_fill = std::min(n, n_fusions);
    for (int i = 0; i < n_fill; i++) {
        labels[i] = finfo->labels[i].c_str();
        if (counts != nullptr) {
            counts[i] = finfo->counts[i];
        }
    }

    return n_fill;
}

// ---- memory-range checks -------------------------------------------------

// reject fusions where an external source overlaps any fused output. the fused
// kernels elide intermediate nodes, so only sources that are not part of the
// fused subgraph can cause read/write races with the output.
static bool ggml_metal_fusion_check_memory_ranges(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        int                            node_count) {
    // some fused kernels write through a tensor that also appears as a source (e.g. the gdn
    // cache cpy), so a source that is the same memory as the output is not an external read
    // source
    auto same_memory = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a->data && b->data && a->data == b->data) {
            return true;
        }
        for (const ggml_tensor * v = a; v; v = v->view_src) {
            if (v == b) {
                return true;
            }
        }
        for (const ggml_tensor * v = b; v; v = v->view_src) {
            if (v == a) {
                return true;
            }
        }
        return false;
    };

    auto nodes_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b || !a->data || !b->data || !a->buffer || !b->buffer) {
            return false;
        }

        if (a->buffer != b->buffer) {
            return false;
        }

        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        return (b_start <= a_start && a_start < b_end) ||
               (a_start <= b_start && b_start < a_end);
    };

    auto is_intermediate = [](const ggml_tensor * src, const ggml_tensor * const * nodes, int j) {
        for (int k = 0; k < j; ++k) {
            if (src == nodes[k]) {
                return true;
            }
            for (const ggml_tensor * view_src = src->view_src; view_src; view_src = view_src->view_src) {
                if (view_src == nodes[k]) {
                    return true;
                }
            }
        }
        return false;
    };

    auto check_dst = [&](const ggml_tensor * dst) {
        for (int j = 0; j < node_count; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = nodes[j]->src[s];
                if (!src || src->op == GGML_OP_NONE || same_memory(src, dst)) {
                    continue;
                }

                if (nodes_overlap(dst, src) && !is_intermediate(src, nodes, j)) {
                    return false;
                }
            }
        }
        return true;
    };

    if (!check_dst(nodes[node_count - 1])) {
        return false;
    }

    for (int offset : fusion->outs) {
        GGML_ASSERT(offset >= 0 && offset < node_count);
        if (!check_dst(nodes[offset])) {
            return false;
        }
    }

    return true;
}

// ---- queries -------------------------------------------------------------

// find the longest pattern matching the node sequence starting at idx
// (idx is a position in node_idxs, which maps to graph node indices)
const ggml_metal_fusion * ggml_metal_fusion_next(
        const ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out) {
    const ggml_metal_fusion * res = nullptr;
    int best = 1;

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        const int n_ops = (int) fusion.ops.size();

        // only look for a longer match than the current best
        if (n_ops <= best) {
            continue;
        }
        if (idx + n_ops > n_idxs) {
            continue;
        }

        const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];

        // the op sequence must match exactly
        bool ok = true;
        for (int j = 0; j < n_ops; j++) {
            nodes[j] = gf->nodes[node_idxs[idx + j]];
            if (nodes[j]->op != fusion.ops[j]) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }

        if (!fusion.unsafe) {
            // common element-wise chain constraints: each node reads the previous one,
            // and all nodes have the same shape
            for (int j = 1; j < n_ops && ok; j++) {
                if (nodes[j]->src[0] != nodes[j - 1] && nodes[j]->src[1] != nodes[j - 1]) {
                    ok = false;
                    break;
                }
                if (!ggml_are_same_shape(nodes[j], nodes[j - 1])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            // primary output is the last node; additional outputs come from fusion.outs
            int outputs_buf[GGML_METAL_FUSION_MAX];
            outputs_buf[0] = node_idxs[idx + n_ops - 1];
            for (size_t i = 0; i < fusion.outs.size(); ++i) {
                const int out_offset = fusion.outs[i];
                GGML_ASSERT(out_offset >= 0 && out_offset < n_ops);
                outputs_buf[i + 1] = node_idxs[idx + out_offset];
            }

            const int n_outputs = 1 + (int) fusion.outs.size();

            // structural subgraph checks (op sequence, elidable uses, view containment)
            if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion.ops.data(), outputs_buf, n_outputs)) {
                continue;
            }
        }

        // pattern-specific checks (the sole validator for unsafe patterns)
        if (fusion.check && !fusion.check(&fusion, nodes, gf, node_idxs, idx, mode)) {
            continue;
        }

        // the compute phase has allocated tensors and can detect aliasing between
        // external sources and fused outputs; the optimizer phase cannot do this yet
        if (mode == GGML_METAL_FUSION_FULL &&
                !ggml_metal_fusion_check_memory_ranges(&fusion, nodes, n_ops)) {
            continue;
        }

        best = n_ops;
        res = &fusion;
    }

    *n_out = best;

    return res;
}

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused, chaining patterns back-to-back. matching runs on the same filtered (view
// transparent) node sequence that the compute phase uses, so the returned count is the raw index
// span from idx to the last matched node (intermediate views are packed along).
int ggml_metal_fusion_max(const ggml_cgraph * gf, int idx) {
    // a view node cannot start a pattern - pack it alone
    if (ggml_op_is_empty(gf->nodes[idx]->op)) {
        return 1;
    }

    // collect the non-view node indices starting at idx; 0-element tensors are included so
    // that empty graphs pack like their non-empty counterparts (see ggml_metal_fusion_filter_ops)
    int idxs[GGML_METAL_FUSION_MAX];
    int n_idxs = 0;
    for (int i = idx; i < gf->n_nodes && n_idxs < GGML_METAL_FUSION_MAX; i++) {
        if (!ggml_op_is_empty(gf->nodes[i]->op)) {
            idxs[n_idxs++] = i;
        }
    }
    if (n_idxs == 0) {
        return 1;
    }

    int total = 0;
    int i_f = 0;

    while (i_f < n_idxs && total < GGML_METAL_FUSION_MAX) {
        int len = 1;
        const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, n_idxs, i_f, GGML_METAL_FUSION_STRUCTURAL, &len);
        if (!fusion || total + len > GGML_METAL_FUSION_MAX) {
            break;
        }

        total += len;
        i_f += len;
    }

    if (i_f == 0) {
        return 1;
    }

    // map the matched non-empty nodes back to the raw index span (views are included)
    return std::min(GGML_METAL_FUSION_MAX, idxs[i_f - 1] - idx + 1);
}
