#include "common.h"
#include "dequantize.h"

// dequantize a quantized KV cache tensor to contiguous F16 before running the F16 flash attention kernels
// - one thread per block; dispatched separately for K and V
// - ref: https://github.com/ggml-org/llama.cpp/pull/27390
template <
    typename block_t,
    short QK,
    void (*deq_t4x4)(device const block_t *, short, thread float4x4 &)>
kernel void kernel_flash_attn_ext_kv_f16(
        constant ggml_metal_kargs_flash_attn_ext_kv_f16 & args,
        device const char * x,
        device       half * x_dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= (uint) args.nblocks) {
        return;
    }

    const uint nb = args.ne0/QK;
    const uint i0 = gid%nb;
    uint ib       = gid/nb;
    const uint i1 = ib%args.ne1;
    ib /= args.ne1;
    const uint i2 = ib%args.ne2;
    const uint i3 = ib/args.ne2;

    const uint64_t offs = i0*args.nb0 + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;

    device const block_t * src = (device const block_t *) (x + offs);
    device half4 * dst = (device half4 *) x_dst + (QK/4)*gid;

    for (short i = 0; i < QK/16; ++i) {
        float4x4 reg;
        deq_t4x4(src, i, reg);
        dst[4*i + 0] = (half4) reg[0];
        dst[4*i + 1] = (half4) reg[1];
        dst[4*i + 2] = (half4) reg[2];
        dst[4*i + 3] = (half4) reg[3];
    }
}

typedef decltype(kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>) kernel_flash_attn_ext_kv_f16_t;

template [[host_name("kernel_flash_attn_ext_kv_q4_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_0, 32, dequantize_q4_0>;
template [[host_name("kernel_flash_attn_ext_kv_q4_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_1, 32, dequantize_q4_1>;
template [[host_name("kernel_flash_attn_ext_kv_q5_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_0, 32, dequantize_q5_0>;
template [[host_name("kernel_flash_attn_ext_kv_q5_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_1, 32, dequantize_q5_1>;
template [[host_name("kernel_flash_attn_ext_kv_q8_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>;
template [[host_name("kernel_flash_attn_ext_kv_nvfp4_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_nvfp4, QK_NVFP4, dequantize_nvfp4>;

// gather the K/V cache rows referenced by the kv_rows lists into contiguous buffers
// - one threadgroup per (row, stream); the attention is then run as a standard dense op over the
//   gathered rows, which avoids the per-tile K/V gather in the main kernels
// - negative rows are padding: filled with zeros, their mask entries are -INF so they contribute nothing
// - T is the K/V cache type
template <typename T>
kernel void kernel_flash_attn_ext_rows(
        constant ggml_metal_kargs_flash_attn_ext_rows & args,
        device const char * k_src,
        device const char * v_src,
        device const int  * rows,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    const int64_t i1 = tgpig[0]; // row index
    const int64_t i3 = tgpig[1]; // stream

    const int64_t row = rows[i1 + i3*args.ne11];

    // gathered layout: [DK, n_rows, n_head_kv, n_streams] and [DV, n_rows, n_head_kv, n_streams]
    device T4 * k_dst = (device T4 *) (dst + i3*args.ne_12_2*args.ne11*args.ne10*sizeof(T));
    device T4 * v_dst = (device T4 *) (dst + args.v_off + i3*args.ne_12_2*args.ne11*args.ne20*sizeof(T));

    // note: the K/V cache is shared by all streams (ne13 = ne23 = 1), the row list selects the rows
    // each thread copies up to 4 T4 values (32 bytes) to keep the memory transactions large

    // K: all heads of this row
    {
        const int64_t per_head = args.ne10/4;

        for (int64_t i2 = 0; i2 < args.ne_12_2; ++i2) {
            for (int64_t i0 = 4*tiitg; i0 < per_head; i0 += 4*ntg.x) {
                const int n = (int) min((int64_t) 4, per_head - i0);

                device T4 * dst4 = k_dst + (i2*args.ne11 + i1)*per_head + i0;

                if (row >= 0) {
                    device const T4 * src4 = (device const T4 *) (k_src + row*args.nb11 + i2*args.nb12) + i0;
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = src4[j];
                    }
                } else {
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = (T4) ((float4) 0.0f);
                    }
                }
            }
        }
    }

    // V: all heads of this row
    {
        const int64_t per_head = args.ne20/4;

        for (int64_t i2 = 0; i2 < args.ne_12_2; ++i2) {
            for (int64_t i0 = 4*tiitg; i0 < per_head; i0 += 4*ntg.x) {
                const int n = (int) min((int64_t) 4, per_head - i0);

                device T4 * dst4 = v_dst + (i2*args.ne11 + i1)*per_head + i0;

                if (row >= 0) {
                    device const T4 * src4 = (device const T4 *) (v_src + row*args.nb21 + i2*args.nb22) + i0;
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = src4[j];
                    }
                } else {
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = (T4) ((float4) 0.0f);
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_flash_attn_ext_rows<half>) kernel_flash_attn_ext_rows_t;

template [[host_name("kernel_flash_attn_ext_rows_f16")]]  kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_rows_bf16")]] kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<bfloat>;
#endif
template [[host_name("kernel_flash_attn_ext_rows_f8_e4m3")]] kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<uint8_t>;

// gather and dequantize the quantized K/V cache rows referenced by the kv_rows lists directly to contiguous F16 buffers
// - one threadgroup per (row, stream); each thread dequantizes one half-block of 16 elements (4 half4 = 32 bytes)
// - negative rows are padding: filled with zeros, their mask entries are -INF so they contribute nothing
template <
    typename block_t,
    short QK,
    void (*deq_t4x4)(device const block_t *, short, thread float4x4 &)>
kernel void kernel_flash_attn_ext_rows_q(
        constant ggml_metal_kargs_flash_attn_ext_rows & args,
        device const char * k_src,
        device const char * v_src,
        device const int  * rows,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr int64_t n_hb = QK/16;

    const int64_t i1 = tgpig[0]; // row index
    const int64_t i3 = tgpig[1]; // stream

    const int64_t row = rows[i1 + i3*args.ne11];

    // gathered layout: [DK, n_rows, n_head_kv, n_streams] and [DV, n_rows, n_head_kv, n_streams] in F16
    device half4 * k_dst = (device half4 *) (dst + i3*args.ne_12_2*args.ne11*args.ne10*sizeof(half));
    device half4 * v_dst = (device half4 *) (dst + args.v_off + i3*args.ne_12_2*args.ne11*args.ne20*sizeof(half));

    // K: all heads of this row
    {
        const int64_t per_head = args.ne10/16;

        for (int64_t i = tiitg; i < args.ne_12_2*per_head; i += ntg.x) {
            const int64_t i2 = i/per_head;
            const int64_t ih = i%per_head;

            device half4 * dst4 = k_dst + ((i2*args.ne11 + i1)*per_head + ih)*4;

            if (row >= 0) {
                const int64_t ib = ih/n_hb;
                const short   il = (short) (ih%n_hb);

                device const block_t * src = (device const block_t *) (k_src + row*args.nb11 + i2*args.nb12) + ib;

                float4x4 reg;
                deq_t4x4(src, il, reg);

                dst4[0] = (half4) reg[0];
                dst4[1] = (half4) reg[1];
                dst4[2] = (half4) reg[2];
                dst4[3] = (half4) reg[3];
            } else {
                dst4[0] = half4(0.0h);
                dst4[1] = half4(0.0h);
                dst4[2] = half4(0.0h);
                dst4[3] = half4(0.0h);
            }
        }
    }

    // V: all heads of this row (skipped when V is a view of K, where args.ne20 == 0)
    {
        const int64_t per_head = args.ne20/16;

        for (int64_t i = tiitg; i < args.ne_12_2*per_head; i += ntg.x) {
            const int64_t i2 = i/per_head;
            const int64_t ih = i%per_head;

            device half4 * dst4 = v_dst + ((i2*args.ne11 + i1)*per_head + ih)*4;

            if (row >= 0) {
                const int64_t ib = ih/n_hb;
                const short   il = (short) (ih%n_hb);

                device const block_t * src = (device const block_t *) (v_src + row*args.nb21 + i2*args.nb22) + ib;

                float4x4 reg;
                deq_t4x4(src, il, reg);

                dst4[0] = (half4) reg[0];
                dst4[1] = (half4) reg[1];
                dst4[2] = (half4) reg[2];
                dst4[3] = (half4) reg[3];
            } else {
                dst4[0] = half4(0.0h);
                dst4[1] = half4(0.0h);
                dst4[2] = half4(0.0h);
                dst4[3] = half4(0.0h);
            }
        }
    }
}

typedef decltype(kernel_flash_attn_ext_rows_q<block_q8_0, 32, dequantize_q8_0>) kernel_flash_attn_ext_rows_q_t;

template [[host_name("kernel_flash_attn_ext_rows_q4_0")]] kernel kernel_flash_attn_ext_rows_q_t kernel_flash_attn_ext_rows_q<block_q4_0, 32, dequantize_q4_0>;
template [[host_name("kernel_flash_attn_ext_rows_q4_1")]] kernel kernel_flash_attn_ext_rows_q_t kernel_flash_attn_ext_rows_q<block_q4_1, 32, dequantize_q4_1>;
template [[host_name("kernel_flash_attn_ext_rows_q5_0")]] kernel kernel_flash_attn_ext_rows_q_t kernel_flash_attn_ext_rows_q<block_q5_0, 32, dequantize_q5_0>;
template [[host_name("kernel_flash_attn_ext_rows_q5_1")]] kernel kernel_flash_attn_ext_rows_q_t kernel_flash_attn_ext_rows_q<block_q5_1, 32, dequantize_q5_1>;
template [[host_name("kernel_flash_attn_ext_rows_q8_0")]] kernel kernel_flash_attn_ext_rows_q_t kernel_flash_attn_ext_rows_q<block_q8_0, 32, dequantize_q8_0>;

constant bool FC_flash_attn_ext_pad_has_mask [[function_constant(FC_FLASH_ATTN_EXT_PAD + 0)]];
constant bool FC_flash_attn_ext_pad_has_rows [[function_constant(FC_FLASH_ATTN_EXT_PAD + 1)]];

constant int32_t FC_flash_attn_ext_pad_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_PAD + 25)]];

// nvfp4 rows gather; kernel_flash_attn_ext_rows_q is defined by upstream PR 34042 (merged before this branch)
template [[host_name("kernel_flash_attn_ext_rows_nvfp4")]] kernel kernel_flash_attn_ext_rows_q_t kernel_flash_attn_ext_rows_q<block_nvfp4, QK_NVFP4, dequantize_nvfp4>;

// pad the last chunk of C elements of k and v into a an extra pad buffer
// - with kv_rows, the rows of the last chunk are gathered through the row list (the K/V cache is shared by all streams)
kernel void kernel_flash_attn_ext_pad(
        constant ggml_metal_kargs_flash_attn_ext_pad & args,
        device const char * k,
        device const char * v,
        device const char * mask,
        device       char * dst,
        device const int  * rows,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t C = FC_flash_attn_ext_pad_ncpsg;

    device char * k_pad    = dst;
    device char * v_pad    = k_pad + args.nb11*C*args.ne_12_2*args.ne_12_3;
    device char * mask_pad = v_pad + args.nb21*C*args.ne_12_2*args.ne_12_3;

    const int32_t icp = args.ne11 % C;
    const int32_t ic0 = args.ne11 - icp;

    const int32_t i1 = tgpig[0];
    const int32_t i2 = tgpig[1];
    const int32_t i3 = tgpig[2];

    if (i2 < args.ne_12_2 && i3 < args.ne_12_3) {
        device char * k_dst = k_pad + args.nb11*i1 + args.nb11*C*i2 + args.nb11*C*args.ne_12_2*i3;
        device char * v_dst = v_pad + args.nb21*i1 + args.nb21*C*i2 + args.nb21*C*args.ne_12_2*i3;

        // the row list of this stream selects the K/V cache rows of the last chunk
        // note: the cache rows can span all K/V heads, so only the per-head bytes are copied
        const int64_t ic  = ic0 + i1;
        const int64_t row = FC_flash_attn_ext_pad_has_rows && ic < args.ne11 ? rows[ic + (int64_t) i3*args.ne11] : -1;

        const bool pad = FC_flash_attn_ext_pad_has_rows ? row < 0 : i1 >= icp;

        const uint64_t nb_k = FC_flash_attn_ext_pad_has_rows && args.nb12 < args.nb11 ? args.nb12 : args.nb11;
        const uint64_t nb_v = FC_flash_attn_ext_pad_has_rows && args.nb22 < args.nb21 ? args.nb22 : args.nb21;

        if (pad) {
            // here it is not important the exact value that will be used as we rely on masking out the scores in the attention
            for (uint64_t i = tiitg; i < nb_k; i += ntg.x) {
                k_dst[i] = 0;
            }
            for (uint64_t i = tiitg; i < nb_v; i += ntg.x) {
                v_dst[i] = 0;
            }
        } else {
            device const char * k_src = FC_flash_attn_ext_pad_has_rows
                ? k + (int64_t) row*args.nb11 + args.nb12*i2
                : k + args.nb11*(ic0 + i1) + args.nb12*i2 + args.nb13*i3;
            device const char * v_src = FC_flash_attn_ext_pad_has_rows
                ? v + (int64_t) row*args.nb21 + args.nb22*i2
                : v + args.nb21*(ic0 + i1) + args.nb22*i2 + args.nb23*i3;

            for (uint64_t i = tiitg; i < nb_k; i += ntg.x) {
                k_dst[i] = k_src[i];
            }
            for (uint64_t i = tiitg; i < nb_v; i += ntg.x) {
                v_dst[i] = v_src[i];
            }
        }
    }

    if (FC_flash_attn_ext_pad_has_mask) {
        if (i2 < args.ne32 && i3 < args.ne33) {
            for (int ib = i1; ib < args.ne31; ib += C) {
                device const half * mask_src = (device const half *)(mask      + args.nb31*ib + args.nb32*i2 + args.nb33*i3) + ic0;
                device       half * mask_dst = (device       half *)(mask_pad) + C*ib + C*args.ne31*i2 + C*args.ne31*args.ne32*i3;

                for (int i = tiitg; i < C; i += ntg.x) {
                    if (i >= icp) {
                        mask_dst[i] = -MAXHALF;
                    } else {
                        mask_dst[i] = mask_src[i];
                    }
                }
            }
        }
    }
}

constant int32_t FC_flash_attn_ext_blk_nqptg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 24)]];
constant int32_t FC_flash_attn_ext_blk_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 25)]];

// scan the blocks of the mask that are not masked
// 0 -     masked (i.e. full of -INF, skip)
// 1 - not masked (i.e. at least one element of the mask is not -INF)
// 2 - all zero
kernel void kernel_flash_attn_ext_blk(
        constant ggml_metal_kargs_flash_attn_ext_blk & args,
        device const char * mask,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    // block size C x Q
    const int32_t Q = FC_flash_attn_ext_blk_nqptg;
    const int32_t C = FC_flash_attn_ext_blk_ncpsg;

    constexpr short NW  = N_SIMDWIDTH;

    const int32_t i3 = tgpig[2]/args.ne32;
    const int32_t i2 = tgpig[2]%args.ne32;
    const int32_t i1 = tgpig[1];
    const int32_t i0 = tgpig[0];

    char res = i0*C + C > args.ne30 || i1*Q + Q > args.ne31 ? 1 : 0;

    device const half * mask_src = (device const half *) (mask + (i1*Q)*args.nb31 + i2*args.nb32 + i3*args.nb33) + i0*C + tiisg;

    // detailed check of the elements of the block
    if ((C > NW || Q > 1) && res == 0) {
        half mmin =  MAXHALF;
        half mmax = -MAXHALF;

        FOR_UNROLL (short j = 0; j < Q; ++j) {
            FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                mmin = min(mmin, mask_src[ii*NW]);
                mmax = max(mmax, mask_src[ii*NW]);
            }

            mask_src += args.nb31/2;
        }

        mmin = simd_min(mmin);
        mmax = simd_max(mmax);

        if (mmax > -MAXHALF) {
            if (mmin == 0.0 && mmax == 0.0) {
                res = 2;
            } else {
                res = 1;
            }
        }
    }

    const int32_t nblk1 = ((args.ne01 + Q - 1)/Q);
    const int32_t nblk0 = ((args.ne30 + C - 1)/C);

    if (tiisg == 0) {
        dst[((i3*args.ne32 + i2)*nblk1 + i1)*nblk0 + i0] = res;
    }
}
// compress the finite entries of each KQ mask row into a list of KV indices (ascending order),
// padded with -1 up to n_kv_max_padded (a multiple of OP_FLASH_ATTN_EXT_VEC_NCPSG)
// one threadgroup per mask row; the mask remains the single source of truth for the values
kernel void kernel_flash_attn_ext_vec_idx(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const half * mask,
        device       int  * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NLOCAL = 32; // max finite positions kept in registers per thread

    const int i1 = tgpig[0];
    const int i2 = tgpig[1];
    const int i3 = tgpig[2];

    device const half * pm  = (device const half *) ((device const char *) mask + i1*args.nb31 + i2*args.nb32 + i3*args.nb33);
    device int * pidx = idx + (((int64_t)i3*args.ne32 + i2)*args.ne31 + i1)*args.n_kv_max_padded;

    const int n  = args.ne30;
    const int q  = n/ntg.x;
    const int r  = n%ntg.x;

    // each thread handles a contiguous slice of the mask row
    const int r0 = q*tiitg + min((int) tiitg, r);
    const int r1 = r0 + q + (tiitg < r ? 1 : 0);

    // count the finite entries in the slice and keep their positions in registers (single mask read)
    int cnt = 0;  // total finite entries in the slice
    int nloc = 0; // finite entries kept in registers
    int local[NLOCAL];
    for (int i = r0; i < r1; ++i) {
        if (isfinite((float) pm[i])) {
            if (nloc < NLOCAL) {
                local[nloc] = i;
                nloc++;
            }
            cnt++;
        }
    }

    const short sgitg = tiitg/NW;
    const short tiisg = tiitg%NW;

    threadgroup int tcount[8];

    // simd_sum is a collective: all lanes must evaluate it
    const int sg_sum = simd_sum(cnt);
    if (tiisg == 0) {
        tcount[sgitg] = sg_sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total = 0;
    for (short s = 0; s < ntg.x/NW; ++s) {
        total += tcount[s];
    }

    // base offset of this thread's slice in the output list (exclusive scan within the simdgroup)
    int sg_base = 0;
    for (short s = 0; s < sgitg; ++s) {
        sg_base += tcount[s];
    }

    // exclusive prefix scan of the per-thread counts within the simdgroup
    int incl = cnt;
    for (int d = 1; d < NW; d <<= 1) {
        const int v = simd_shuffle_up(incl, d);
        if (tiisg >= d) {
            incl += v;
        }
    }
    const int base = sg_base + (incl - cnt);

    // write the finite positions in order; if the hint is violated, keep only the first n_kv_max entries
    int j = 0;
    for (; j < nloc && base + j < args.n_kv_max; ++j) {
        pidx[base + j] = local[j];
    }

    // a dense mask may have more than NLOCAL finite entries in a slice; re-read the mask to write the rest
    if (cnt > nloc && base + nloc < args.n_kv_max) {
        int j2 = 0;
        for (int i = r0; i < r1; ++i) {
            if (isfinite((float) pm[i])) {
                if (j2 >= nloc) {
                    pidx[base + j2] = i;
                }
                j2++;
                if (base + j2 >= args.n_kv_max) {
                    break;
                }
            }
        }
    }

    // pad the tail of the list with -1
    const int count = min(total, args.n_kv_max);
    for (int i = count + tiitg; i < args.n_kv_max_padded; i += ntg.x) {
        pidx[i] = -1;
    }
}

constant int32_t FC_flash_attn_ext_vec_reduce_DV  [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 0)]];
constant int32_t FC_flash_attn_ext_vec_reduce_NWG [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 1)]];

kernel void kernel_flash_attn_ext_vec_reduce(
        constant ggml_metal_kargs_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
#define NWG (FC_flash_attn_ext_vec_reduce_NWG)
#define DV  (FC_flash_attn_ext_vec_reduce_DV)

    const uint64_t rid = tgpig;

    const short iwg = tiisg;

    device const float  * ss    = (device const float  *) htmp + (uint64_t)args.nrows*DV*NWG;

    float S = ss[rid*(2*NWG) + 2*iwg + 0];
    float M = ss[rid*(2*NWG) + 2*iwg + 1];

    const float m  = simd_max(M);
    const float ms = exp(M - m);

    S = simd_sum(S*ms);
    S = S == 0.0f ? 0.0f : 1.0f/S;

    const short DV4 = DV/4;

    device const float4 * htmp4 = (device const float4 *) htmp + rid*DV4*NWG;
    device       float4 * dst4  = (device       float4 *) dst  + rid*DV4;

    for (short i = sgitg; i < DV4; i += NWG) {
        const float4 v = simd_sum(htmp4[i*NWG + iwg]*ms);

        if (iwg == 0) {
            dst4[i] = v*S;
        }
    }

#undef NWG
#undef DV
}

constant short FC_lightning_indexer_nh [[function_constant(FC_LIGHTNING_INDEXER + 0)]];

template<
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread half4x4 &)>
kernel void kernel_lightning_indexer(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK    = OP_LIGHTNING_INDEXER_DK;
    const     short NH    = FC_lightning_indexer_nh;
    constexpr short NHPTG = OP_LIGHTNING_INDEXER_NHPTG;
    constexpr short NKPSG = OP_LIGHTNING_INDEXER_NKPSG;
    constexpr short NSG   = OP_LIGHTNING_INDEXER_NSG;
    constexpr short NBPTG = OP_LIGHTNING_INDEXER_NBPTG;

    constexpr short DK4  = DK/4;
    constexpr short DK8  = DK/8;
    constexpr short DK16 = DK/16;

    constexpr short NK  = NKPSG*NSG; // keys    per threadgroup
    constexpr short NTG = 32*NSG;    // threads per threadgroup

    const int i_stream = tgpig.z;
    const int i_kv_0   = tgpig.x*NK;            // first key of this threadgroup
    const int i_kv     = i_kv_0 + sgitg*NKPSG;  // first key of this simdgroup

    threadgroup half sk[NK * DK16 * 16];
    threadgroup half4x4 * sk4x4 = (threadgroup half4x4 *) sk;

    for (short i = tiitg; i < NK*DK16; i += NTG) {
        const short ik  = i/DK16;
        const short i16 = i%DK16;

        half4x4 tmp;

        if (i_kv_0 + ik < args.n_kv) {
            device const kd4x4_t * kr = (device const kd4x4_t *) (k + (i_kv_0 + ik)*args.nbk2 + i_stream*args.nbk3);

            deq_k(kr + i16/nl_k, i16%nl_k, tmp);
        } else {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                tmp[j] = half4(0.0h);
            }
        }

        sk4x4[i] = tmp;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // K tile of this simdgroup, transposed to [DK, NKPSG]
    simdgroup_half8x8 mk[DK8];

    FOR_UNROLL (short i = 0; i < DK8; ++i) {
        simdgroup_load(mk[i], sk + sgitg*NKPSG*DK + 8*i, DK, 0, true);
    }

    threadgroup half4   sq4[NHPTG*DK4];
    threadgroup half  * sq = (threadgroup half *) sq4;

    threadgroup float sw [NHPTG];
    threadgroup float sqk[NSG*NHPTG*NKPSG];

    const int i_batch_0 = tgpig.y*NBPTG;
    const int n_batch   = min((int) NBPTG, args.n_batch - i_batch_0);

    for (short ib = 0; ib < n_batch; ++ib) {
        const int i_batch = i_batch_0 + ib;

        device const char * pq = q + i_batch*args.nbq2 + i_stream*args.nbq3;
        device const char * pw = w + i_batch*args.nbw1 + i_stream*args.nbw3;

        float score = 0.0f;

        FOR_UNROLL (short i_head = 0; i_head < NH; i_head += NHPTG) {
            // stage the Q tile [DK, NHPTG] and the (prescaled) head weights, heads past NH are zero
            for (short i = tiitg; i < NHPTG*DK4; i += NTG) {
                const short ih = i/DK4;
                const short i4 = i%DK4;

                if (i_head + ih < NH) {
                    device const float4 * q4 = (device const float4 *) (pq + (i_head + ih)*args.nbq1);

                    sq4[ih*DK4 + i4] = half4(q4[i4]);
                } else {
                    sq4[ih*DK4 + i4] = half4(0.0h);
                }
            }

            if (tiitg < NHPTG) {
                sw[tiitg] = i_head + tiitg < NH ? ((device const float *) pw)[i_head + tiitg] : 0.0f;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_half8x8 mq;

                simdgroup_load(mq, sq + 8*i, DK, 0, false);
                simdgroup_multiply_accumulate(mqk, mq, mk[i], mqk);
            }

            threadgroup float * pqk = sqk + sgitg*NHPTG*NKPSG;

            simdgroup_store(mqk, pqk, NKPSG, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // one lane per key: ReLU, apply the head weight and accumulate over the head tile
            if (tiisg < NKPSG) {
                FOR_UNROLL (short ih = 0; ih < NHPTG; ++ih) {
                    score += max(pqk[ih*NKPSG + tiisg], 0.0f)*sw[ih];
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tiisg < NKPSG) {
            const int ik = i_kv + tiisg;
            if (ik < args.n_kv) {
                device const half  * pm = (device const half  *) (m   + i_batch*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                device       float * pd = (device       float *) (dst + i_batch*args.nb1  + i_stream*args.nb3);

                pd[ik] = score + (float) pm[ik];
            }
        }
    }
}

typedef decltype(kernel_lightning_indexer<half4x4, 1, dequantize_f16>) kernel_lightning_indexer_t;

template [[host_name("kernel_lightning_indexer_f32")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<float4x4, 1, dequantize_f32>;
template [[host_name("kernel_lightning_indexer_f16")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<half4x4,  1, dequantize_f16>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_lightning_indexer_bf16")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<bfloat4x4, 1, dequantize_bf16>;
#endif

template [[host_name("kernel_lightning_indexer_q4_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_lightning_indexer_q4_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_lightning_indexer_q5_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_lightning_indexer_q5_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_lightning_indexer_q8_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_lightning_indexer_f8_e4m3")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_f8_e4m3, 2, dequantize_f8_e4m3>;
template [[host_name("kernel_lightning_indexer_nvfp4")]]   kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_nvfp4,   4, dequantize_nvfp4>;

// lightning indexer for a few query tokens (decode and speculative verify, up to 8 tokens). One threadgroup per
// query token and range of args.nkptg keys, one simdgroup per 8 query heads. Each simdgroup keeps the 8 x DK slice
// of Q^T of its heads in registers (staged once through threadgroup memory), then walks its key range in chunks of
// NKC keys: stage the chunk, 8x8 tile products K*Q^T with one independent accumulator per 8-key tile, then one lane
// per key sums ReLU(qk)*w over the heads in order (the order of kernel_lightning_indexer). An earlier version
// restaged all of Q for every 8 keys, so it read 16x more Q than K (205 -> 73 us at 36864 keys, 64 heads).
// threadgroup memory: max(NH*DK halves, NKC*DK halves + NH*NKC floats) + NH floats. Needs NH % 8 == 0, NH <= 64.
template<
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread half4x4 &)>
kernel void kernel_lightning_indexer_dec(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        threadgroup  half * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {
    constexpr short DK    = OP_LIGHTNING_INDEXER_DK;
    const     short NH    = FC_lightning_indexer_nh;
    constexpr short NHPTG = OP_LIGHTNING_INDEXER_NHPTG; // heads per simdgroup tile
    constexpr short NKC   = OP_LIGHTNING_INDEXER_NKC;   // keys per chunk

    constexpr short DK4  = DK/4;
    constexpr short DK8  = DK/8;
    constexpr short DK16 = DK/16;

    const short NTG = ntg.x*ntg.y;

    const int i_stream = tgpig.z;
    const int ib       = tgpig.y; // query token
    const int kv0      = tgpig.x*args.nkptg;
    const int kv1      = min(kv0 + args.nkptg, args.n_kv);

    const int nreg = max(NH*DK*2, NKC*DK*2 + NH*NKC*4); // bytes of the shared region

    threadgroup half    * sq    = shmem;                                    // [NH][DK]   (first)
    threadgroup half4   * sq4   = (threadgroup half4   *) sq;
    threadgroup half    * sk    = shmem;                                    // [NKC][DK]  (then)
    threadgroup half4x4 * sk4x4 = (threadgroup half4x4 *) sk;
    threadgroup float   * sqk   = (threadgroup float   *) (sk + NKC*DK);    // [NH][NKC]
    threadgroup float   * sw    = (threadgroup float   *) ((threadgroup char *) shmem + nreg); // [NH]

    {
        device const char * pq = q + ib*args.nbq2 + i_stream*args.nbq3;
        device const char * pw = w + ib*args.nbw1 + i_stream*args.nbw3;

        for (short i = tiitg; i < NH*DK4; i += NTG) {
            const short ih = i/DK4;
            const short i4 = i%DK4;

            device const float4 * q4 = (device const float4 *) (pq + ih*args.nbq1);

            sq4[ih*DK4 + i4] = half4(q4[i4]);
        }
        for (short i = tiitg; i < NH; i += NTG) {
            sw[i] = ((device const float *) pw)[i];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Q^T of this simdgroup's heads [8*sgitg, 8*sgitg + 8), kept in registers
    simdgroup_half8x8 mq[DK8];
    FOR_UNROLL (short i = 0; i < DK8; ++i) {
        simdgroup_load(mq[i], sq + sgitg*NHPTG*DK + 8*i, DK, 0, true);
    }

    device const half * pm = (device const half *) (m   + ib*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
    device      float * pd = (device      float *) (dst + ib*args.nb1  + i_stream*args.nb3);

    for (int i_kv = kv0; i_kv < kv1; i_kv += NKC) {
        threadgroup_barrier(mem_flags::mem_threadgroup); // Q loads / previous chunk done

        for (short i = tiitg; i < NKC*DK16; i += NTG) {
            const short ik  = i/DK16;
            const short i16 = i%DK16;

            half4x4 tmp;

            if (i_kv + ik < kv1) {
                device const kd4x4_t * kr = (device const kd4x4_t *) (k + (i_kv + ik)*args.nbk2 + i_stream*args.nbk3);

                deq_k(kr + i16/nl_k, i16%nl_k, tmp);
            } else {
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    tmp[j] = half4(0.0h);
                }
            }

            sk4x4[i] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            simdgroup_float8x8 mqk[NKC/8];
            FOR_UNROLL (short kt = 0; kt < NKC/8; ++kt) {
                mqk[kt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                FOR_UNROLL (short kt = 0; kt < NKC/8; ++kt) {
                    simdgroup_half8x8 mk;

                    simdgroup_load(mk, sk + kt*8*DK + 8*i, DK, 0, false);
                    simdgroup_multiply_accumulate(mqk[kt], mk, mq[i], mqk[kt]); // [key][head]
                }
            }

            FOR_UNROLL (short kt = 0; kt < NKC/8; ++kt) {
                simdgroup_store(mqk[kt], sqk + sgitg*NHPTG*NKC + kt*8, NKC, 0, true); // -> [head][key]
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // one lane per key: ReLU, head weight, summed over the heads in order
        if (tiitg < NKC) {
            float score = 0.0f;
            for (short t = 0; t < NH/NHPTG; ++t) {
                threadgroup const float * pqk = sqk + t*NHPTG*NKC;
                FOR_UNROLL (short ih = 0; ih < NHPTG; ++ih) {
                    score += max(pqk[ih*NKC + tiitg], 0.0f)*sw[t*NHPTG + ih];
                }
            }

            const int ik = i_kv + tiitg;
            if (ik < kv1) {
                pd[ik] = score + (float) pm[ik];
            }
        }
    }
}

typedef decltype(kernel_lightning_indexer_dec<half4x4, 1, dequantize_f16>) kernel_lightning_indexer_dec_t;

template [[host_name("kernel_lightning_indexer_dec_f32")]]  kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<float4x4, 1, dequantize_f32>;
template [[host_name("kernel_lightning_indexer_dec_f16")]]  kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<half4x4,  1, dequantize_f16>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_lightning_indexer_dec_bf16")]] kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<bfloat4x4, 1, dequantize_bf16>;
#endif

template [[host_name("kernel_lightning_indexer_dec_q4_0")]] kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_lightning_indexer_dec_q4_1")]] kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_lightning_indexer_dec_q5_0")]] kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_lightning_indexer_dec_q5_1")]] kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_lightning_indexer_dec_q8_0")]] kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_lightning_indexer_dec_nvfp4")]]   kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<block_nvfp4,   4, dequantize_nvfp4>;
template [[host_name("kernel_lightning_indexer_dec_f8_e4m3")]] kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<block_f8_e4m3, 2, dequantize_f8_e4m3>;

// decode attention for one query token with many query heads per K/V head (DeepSeek-V4: 64 heads on
// one KV head, head size 512, K == V). the vec kernel walks the keys once per query head; here a
// threadgroup takes 8 query heads of one KV head and a contiguous range of 16-key blocks (one of nwg
// splits). each of its 4 simdgroups owns a 128-wide slice of the head dimension: it keeps that slice
// of Q^T in registers, loads the K tiles of the slice straight from device memory, computes its part
// of the scores K*Q^T, and after the softmax reuses the same tiles as V for O += P*V (K == V). a key
// row is thus read once per 8 heads, the dot products run on the matrix units, and threadgroup memory
// holds only the score block, so several threadgroups share a core. the unnormalized partial results
// (O, S, M per head and split) are merged by kernel_flash_attn_ext_mqa_reduce; the attention sink is
// folded into split 0. keys are dense rows (args.ne11 % 16 == 0); sparse lists are gathered first by
// kernel_flash_attn_ext_mqa_gather.
kernel void kernel_flash_attn_ext_mqa_f16_dk512(
        constant ggml_metal_kargs_flash_attn_ext_mqa & args,
        device const char * q,
        device const char * k,
        device const char * mask,
        device const char * sinks,
        device       char * dst,
        threadgroup  half * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short D   = 512;
    constexpr short D4  = D/4;
    constexpr short DS  = D/4;  // head-dimension slice of a simdgroup
    constexpr short NT  = DS/8; // 8x8 tiles per slice
    constexpr short R   = 8;    // query heads per threadgroup
    constexpr short C   = 16;   // keys per block

    const int iwg = tgpig.x;
    const int ih0 = tgpig.y*R;
    const int iq3 = tgpig.z;

    const int ik2 = ih0/(args.ne02/args.ne_12_2);
    const int ik3 = iq3/(args.ne03/args.ne_12_3);

    threadgroup float * ss  = (threadgroup float *) shmem;              // [4][C][R] partial scores
    threadgroup half  * sp  = (threadgroup half  *) (ss + 4*C*R);       // [R][C] probabilities
    threadgroup float * sf  = (threadgroup float *) (sp + R*C);         // [R][R] diagonal rescale
    threadgroup half  * sqt = (threadgroup half  *) (sf + R*R);         // [D][R] queries, transposed (setup only)

    for (int i = tiitg; i < R*D; i += 128) {
        const int r = i/D;
        const int d = i%D;
        sqt[d*R + r] = (half) ((device const float *) (q + (ih0 + r)*args.nb02 + iq3*args.nb03))[d];
    }
    if (tiitg < R*R) {
        sf[tiitg] = 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short d1 = sgitg*DS;

    simdgroup_half8x8 mq[NT];
    for (short t = 0; t < NT; ++t) {
        simdgroup_load(mq[t], sqt + (d1 + 8*t)*R, R);
    }

    simdgroup_float8x8 lo[NT];
    for (short t = 0; t < NT; ++t) {
        lo[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    // softmax state: thread -> (row r, column c) of the R x C score block
    const short r = tiitg/C;
    const short c = tiitg%C;

    float M = -FLT_MAX/2;
    float S = 0.0f;

    const int nblk = args.ne11/C;
    const int bpw  = (nblk + args.nwg - 1)/args.nwg;
    const int kb0  = iwg*bpw*C;
    const int kb1  = min(args.ne11, (iwg + 1)*bpw*C);

    device const half * pm = (device const half *) (mask + (iq3%args.ne33)*args.nb33);

    const int ks = args.nb11/sizeof(half); // key row stride in halfs
    device const half * kbase = (device const half *) (k + ik2*args.nb12 + ik3*args.nb13) + d1;

    for (int kb = kb0; kb < kb1; kb += C) {
        const float mv = tiisg < C ? (float) pm[kb + tiisg] : -INFINITY;
        if (simd_max(mv) == -INFINITY) {
            continue; // all 16 keys masked (the same decision in every simdgroup)
        }

        simdgroup_half8x8 mk0[NT];
        simdgroup_half8x8 mk1[NT];
        for (short t = 0; t < NT; ++t) {
            simdgroup_load(mk0[t], kbase + (int64_t)(kb + 0)*ks + 8*t, ks);
            simdgroup_load(mk1[t], kbase + (int64_t)(kb + 8)*ks + 8*t, ks);
        }

        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (short t = 0; t < NT; ++t) {
            simdgroup_multiply_accumulate(acc0, mk0[t], mq[t], acc0);
            simdgroup_multiply_accumulate(acc1, mk1[t], mq[t], acc1);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // the previous block is done with ss / sp / sf

        simdgroup_store(acc0, ss + sgitg*C*R + 0*R, R);
        simdgroup_store(acc1, ss + sgitg*C*R + 8*R, R);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax over the block (the 16 threads of a row are 16 adjacent simd lanes)
        {
            const float s = (ss[0*C*R + c*R + r] + ss[1*C*R + c*R + r] + ss[2*C*R + c*R + r] + ss[3*C*R + c*R + r])*args.scale
                          + (float) pm[kb + c];

            float mx = s;
            mx = max(mx, simd_shuffle_xor(mx, 8));
            mx = max(mx, simd_shuffle_xor(mx, 4));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(mx, simd_shuffle_xor(mx, 1));

            const float Mn = max(M, mx);
            const float p  = exp(s - Mn);

            float ps = p;
            ps += simd_shuffle_xor(ps, 8);
            ps += simd_shuffle_xor(ps, 4);
            ps += simd_shuffle_xor(ps, 2);
            ps += simd_shuffle_xor(ps, 1);

            const float f = exp(M - Mn);

            S = S*f + ps;
            M = Mn;

            sp[r*C + c] = (half) p;
            if (c == 0) {
                sf[r*R + r] = f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(f)*O + P*V over the slice, V tiles == the K tiles already in registers
        {
            simdgroup_float8x8 mf;
            simdgroup_half8x8  mp0;
            simdgroup_half8x8  mp1;
            simdgroup_load(mf,  sf, R);
            simdgroup_load(mp0, sp,     C);
            simdgroup_load(mp1, sp + 8, C);

            for (short t = 0; t < NT; ++t) {
                simdgroup_multiply(lo[t], mf, lo[t]);
                simdgroup_multiply_accumulate(lo[t], mp0, mk0[t], lo[t]);
                simdgroup_multiply_accumulate(lo[t], mp1, mk1[t], lo[t]);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // attention sink of each head, folded into split 0; O is rescaled by diag(ms) on the way out
    if (c == 0) {
        float ms = 1.0f;
        if (args.has_sinks && iwg == 0) {
            const float sv = ((device const float *) sinks)[ih0 + r];
            const float Mn = max(M, sv);
            ms = exp(M - Mn);
            S  = S*ms + exp(sv - Mn);
            M  = Mn;
        }
        sf[r*R + r] = ms;

        const uint64_t rid = (uint64_t) iq3*args.ne02 + ih0 + r;
        device float * ssm = (device float *) dst + (uint64_t) args.nwg*args.nrows*D;
        ssm[2*((uint64_t) iwg*args.nrows + rid) + 0] = S;
        ssm[2*((uint64_t) iwg*args.nrows + rid) + 1] = M;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 mf;
    simdgroup_load(mf, sf, R);

    // O to the split's contiguous [R][D] block
    device float * o = (device float *) dst + ((uint64_t) iwg*args.nrows + (uint64_t) iq3*args.ne02 + ih0)*D + d1;
    for (short t = 0; t < NT; ++t) {
        simdgroup_multiply(lo[t], mf, lo[t]);
        simdgroup_store(lo[t], o + 8*t, D);
    }
}

// prompt attention of kernel_flash_attn_ext_mqa_f16_dk512: many query tokens, the sparse key list of every
// token read through its index list (kernel_flash_attn_ext_vec_idx: finite mask entries, ascending, padded
// with -1). a threadgroup takes 8 query heads of one token and walks its list in blocks of 16 keys, staged
// in threadgroup memory because the rows are scattered; the rest is the decode kernel. there are no key
// splits: the result is normalized and written to dst directly
kernel void kernel_flash_attn_ext_mqa_prefill_f16_dk512(
        constant ggml_metal_kargs_flash_attn_ext_mqa & args,
        device const char * q,
        device const char * k,
        device const char * mask,
        device const char * sinks,
        device const char * idx,
        device       char * dst,
        threadgroup  half * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short D   = 512;
    constexpr short D4  = D/4;
    constexpr short DS  = D/4;  // head-dimension slice of a simdgroup
    constexpr short NT  = DS/8; // 8x8 tiles per slice
    constexpr short R   = 8;    // query heads per threadgroup
    constexpr short C   = 16;   // keys per block
    constexpr short LK  = D + 8; // row stride of the staged keys (halfs): offset the rows in the banks

    // a few tokens: the key list is split over nwg threadgroups (the partial results are merged by
    // kernel_flash_attn_ext_mqa_reduce), so the grid still fills the GPU
    const int iwg = tgpig.x % args.nwg;
    const int ih0 = (tgpig.x/args.nwg)*R;
    const int iq1 = tgpig.y;
    const int iq3 = tgpig.z;

    const int ik2 = ih0/(args.ne02/args.ne_12_2);
    const int ik3 = iq3/(args.ne03/args.ne_12_3);

    threadgroup float * ss  = (threadgroup float *) shmem;              // [4][C][R] partial scores
    threadgroup half  * sp  = (threadgroup half  *) (ss + 4*C*R);       // [R][C] probabilities
    threadgroup float * sf  = (threadgroup float *) (sp + R*C);         // [R][R] diagonal rescale
    threadgroup int   * sr  = (threadgroup int   *) (sf + R*R);         // [C] key rows of the block
    threadgroup float * sm  = (threadgroup float *) (sr + C);           // [C] their mask values
    threadgroup half  * sk  = (threadgroup half  *) (sm + C);           // [C][LK] staged keys
    threadgroup half  * sqt = sk;                                       // [D][R] queries, transposed (setup only)

    for (int i = tiitg; i < R*D; i += 128) {
        const int r = i/D;
        const int d = i%D;
        sqt[d*R + r] = (half) ((device const float *) (q + (uint64_t) iq1*args.nb01 + (ih0 + r)*args.nb02 + iq3*args.nb03))[d];
    }
    if (tiitg < R*R) {
        sf[tiitg] = 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short d1 = sgitg*DS;

    simdgroup_half8x8 mq[NT];
    for (short t = 0; t < NT; ++t) {
        simdgroup_load(mq[t], sqt + (d1 + 8*t)*R, R);
    }

    simdgroup_float8x8 lo[NT];
    for (short t = 0; t < NT; ++t) {
        lo[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    // softmax state: thread -> (row r, column c) of the R x C score block
    const short r = tiitg/C;
    const short c = tiitg%C;

    float M = -FLT_MAX/2;
    float S = 0.0f;

    device const half * pm = (device const half *) (mask + (uint64_t) iq1*args.nb31 + (iq3%args.ne33)*args.nb33);
    device const int  * pi = (device const int  *) idx + (((int64_t) iq3*args.ne32)*args.ne31 + iq1)*args.n_kv_max_padded;

    device const char * kbase = k + ik2*args.nb12 + ik3*args.nb13;

    const int nblk = args.n_kv_max_padded/C;
    const int bpw  = (nblk + args.nwg - 1)/args.nwg;
    const int kb1  = min(args.n_kv_max_padded, (iwg + 1)*bpw*C);

    for (int kb = iwg*bpw*C; kb < kb1; kb += C) {
        threadgroup_barrier(mem_flags::mem_threadgroup); // the previous block is done with sk / ss / sp / sf / sr / sm

        if (tiitg < C) {
            const int row = pi[kb + tiitg];
            sr[tiitg] = row;
            sm[tiitg] = row >= 0 ? (float) pm[row] : -INFINITY;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sr[0] < 0) {
            break; // the list is compact: no keys left
        }

        // stage the 16 key rows, one half4 per thread and row
        for (short j = 0; j < C; ++j) {
            const int row = sr[j];
            half4 v = 0.0h;
            if (row >= 0) {
                v = ((device const half4 *) (kbase + (uint64_t) row*args.nb11))[tiitg];
            }
            ((threadgroup half4 *) (sk + j*LK))[tiitg] = v;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 mk0[NT];
        simdgroup_half8x8 mk1[NT];
        for (short t = 0; t < NT; ++t) {
            simdgroup_load(mk0[t], sk + 0*LK + d1 + 8*t, LK);
            simdgroup_load(mk1[t], sk + 8*LK + d1 + 8*t, LK);
        }

        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (short t = 0; t < NT; ++t) {
            simdgroup_multiply_accumulate(acc0, mk0[t], mq[t], acc0);
            simdgroup_multiply_accumulate(acc1, mk1[t], mq[t], acc1);
        }

        simdgroup_store(acc0, ss + sgitg*C*R + 0*R, R);
        simdgroup_store(acc1, ss + sgitg*C*R + 8*R, R);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax over the block (the 16 threads of a row are 16 adjacent simd lanes)
        {
            const float s = (ss[0*C*R + c*R + r] + ss[1*C*R + c*R + r] + ss[2*C*R + c*R + r] + ss[3*C*R + c*R + r])*args.scale
                          + sm[c];

            float mx = s;
            mx = max(mx, simd_shuffle_xor(mx, 8));
            mx = max(mx, simd_shuffle_xor(mx, 4));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(mx, simd_shuffle_xor(mx, 1));

            const float Mn = max(M, mx);
            const float p  = exp(s - Mn);

            float ps = p;
            ps += simd_shuffle_xor(ps, 8);
            ps += simd_shuffle_xor(ps, 4);
            ps += simd_shuffle_xor(ps, 2);
            ps += simd_shuffle_xor(ps, 1);

            const float f = exp(M - Mn);

            S = S*f + ps;
            M = Mn;

            sp[r*C + c] = (half) p;
            if (c == 0) {
                sf[r*R + r] = f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(f)*O + P*V over the slice, V tiles == the K tiles already in registers
        {
            simdgroup_float8x8 mf;
            simdgroup_half8x8  mp0;
            simdgroup_half8x8  mp1;
            simdgroup_load(mf,  sf, R);
            simdgroup_load(mp0, sp,     C);
            simdgroup_load(mp1, sp + 8, C);

            for (short t = 0; t < NT; ++t) {
                simdgroup_multiply(lo[t], mf, lo[t]);
                simdgroup_multiply_accumulate(lo[t], mp0, mk0[t], lo[t]);
                simdgroup_multiply_accumulate(lo[t], mp1, mk1[t], lo[t]);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // dst is [D, heads, tokens, streams]: the 8 heads of the group are 8 consecutive rows
    const uint64_t rid0 = ((uint64_t) iq3*args.ne01 + iq1)*args.ne02 + ih0;

    // attention sink of each head, folded into split 0. one split: O is scaled by diag(ms/S) and written to dst; several:
    // O is scaled by diag(ms) and written with S and M to the temp buffer, kernel_flash_attn_ext_mqa_reduce merges them
    if (c == 0) {
        float ms = 1.0f;
        if (args.has_sinks && iwg == 0) {
            const float sv = ((device const float *) sinks)[ih0 + r];
            const float Mn = max(M, sv);
            ms = exp(M - Mn);
            S  = S*ms + exp(sv - Mn);
            M  = Mn;
        }
        if (args.nwg == 1) {
            sf[r*R + r] = S == 0.0f ? 0.0f : ms/S;
        } else {
            sf[r*R + r] = ms;

            device float * ssm = (device float *) dst + (uint64_t) args.nwg*args.nrows*D;
            ssm[2*((uint64_t) iwg*args.nrows + rid0 + r) + 0] = S;
            ssm[2*((uint64_t) iwg*args.nrows + rid0 + r) + 1] = M;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 mf;
    simdgroup_load(mf, sf, R);

    device float * o = (device float *) dst + ((uint64_t) iwg*args.nrows + rid0)*D + d1;
    for (short t = 0; t < NT; ++t) {
        simdgroup_multiply(lo[t], mf, lo[t]);
        simdgroup_store(lo[t], o + 8*t, D);
    }
}

// gather the sparse key list of kernel_flash_attn_ext_mqa_f16_dk512 into contiguous rows plus a
// compact mask (-INF for padding), so the attention kernel always reads dense key blocks
kernel void kernel_flash_attn_ext_mqa_gather(
        constant ggml_metal_kargs_flash_attn_ext_mqa & args,
        device const char * k,
        device const char * mask,
        device const char * idx,
        device       char * dst_k,
        device       char * dst_m,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    constexpr short D4 = 512/4;

    const int j = tgpig;

    const int row = ((device const int *) idx)[j];
    const float mv = row >= 0 ? (float) ((device const half *) mask)[row] : -INFINITY;

    half4 v = 0.0h;
    if (mv != -INFINITY) {
        v = ((device const half4 *) (k + (uint64_t) row*args.nb11))[tiitg];
    }
    ((device half4 *) dst_k)[(uint64_t) j*D4 + tiitg] = v;

    if (tiitg == 0) {
        ((device half *) dst_m)[j] = (half) mv;
    }
}

// merge the nwg partial results of kernel_flash_attn_ext_mqa_f16_dk512: one threadgroup per row
// (query head), one float4 of the 512-wide output per thread
kernel void kernel_flash_attn_ext_mqa_reduce(
        constant ggml_metal_kargs_flash_attn_ext_mqa & args,
        device const char * tmp,
        device       char * dst,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    constexpr short D4 = 512/4;

    const uint64_t rid = tgpig;

    device const float  * ssm = (device const float  *) tmp + (uint64_t) args.nwg*args.nrows*D4*4;
    device const float4 * o4  = (device const float4 *) tmp;

    float m = -FLT_MAX;
    for (int w = 0; w < args.nwg; ++w) {
        m = max(m, ssm[2*((uint64_t) w*args.nrows + rid) + 1]);
    }

    float  S = 0.0f;
    float4 O = 0.0f;
    for (int w = 0; w < args.nwg; ++w) {
        const float ms = exp(ssm[2*((uint64_t) w*args.nrows + rid) + 1] - m);
        S += ssm[2*((uint64_t) w*args.nrows + rid) + 0]*ms;
        O += o4[((uint64_t) w*args.nrows + rid)*D4 + tiitg]*ms;
    }

    ((device float4 *) dst)[rid*D4 + tiitg] = S == 0.0f ? 0.0f : O/S;
}
