#include "common.h"

constant bool FC_norm_use_scale [[function_constant(FC_NORM + 0)]];

// hyper-connections with N streams per element and constant weights, one threadgroup per token:
//   W: s' = mix*s + write*u          (the update u of a block goes into the streams)
//      y  = rms_norm(read*s')*norm   (the normalized input of the next block)
// without W only y, from the streams as they are
template <short N, bool W>
kernel void kernel_hc_streams_impl(
        constant ggml_metal_kargs_hc_streams & args,
        device const float * mix,
        device const float * write,
        device const float * read,
        device const float * norm,
        device const float * src_s,
        device const float * src_u,
        device       float * dst_s,
        device       float * dst_y,
        threadgroup  float * shmem_f32 [[threadgroup(0)]],
        uint    tgpig[[threadgroup_position_in_grid]],
        ushort  tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort    ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int64_t i1 = (int64_t) tgpig*args.n_embd;

    device const float * s = src_s + i1*N;
    device const float * u = src_u + i1;
    device       float * d = dst_s + i1*N;
    device       float * y = dst_y + i1;

    float m[N*N];
    float w[N];
    float r[N];

    for (short o = 0; o < N; ++o) {
        r[o] = read[o];
        if (W) {
            w[o] = write[o];
            for (short j = 0; j < N; ++j) {
                m[o*N + j] = mix[o*N + j];
            }
        }
    }

    float sumf = 0.0f;

    for (int i = tpitg; i < args.n_embd; i += ntg) {
        float v = 0.0f;

        if (W) {
            float si[N];
            for (short j = 0; j < N; ++j) {
                si[j] = s[i*N + j];
            }
            const float ui = u[i];

            for (short o = 0; o < N; ++o) {
                float t = w[o]*ui;
                for (short j = 0; j < N; ++j) {
                    t += m[o*N + j]*si[j];
                }
                d[i*N + o] = t;
                v += r[o]*t;
            }
        } else {
            for (short j = 0; j < N; ++j) {
                v += r[j]*s[i*N + j];
            }
        }

        y[i] = v;
        sumf += v*v;
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = simd_sum(shmem_f32[tiisg]);

    const float scale = 1.0f/sqrt(sumf/args.n_embd + args.eps);

    // every thread reads back only what it wrote
    for (int i = tpitg; i < args.n_embd; i += ntg) {
        y[i] = (y[i]*scale)*norm[i];
    }
}

typedef decltype(kernel_hc_streams_impl<3, true>) kernel_hc_streams_t;

template [[host_name("kernel_hc_streams_write_read_n2_f32")]] kernel kernel_hc_streams_t kernel_hc_streams_impl<2, true>;
template [[host_name("kernel_hc_streams_write_read_n3_f32")]] kernel kernel_hc_streams_t kernel_hc_streams_impl<3, true>;
template [[host_name("kernel_hc_streams_write_read_n4_f32")]] kernel kernel_hc_streams_t kernel_hc_streams_impl<4, true>;
template [[host_name("kernel_hc_streams_read_n2_f32")]]       kernel kernel_hc_streams_t kernel_hc_streams_impl<2, false>;
template [[host_name("kernel_hc_streams_read_n3_f32")]]       kernel kernel_hc_streams_t kernel_hc_streams_impl<3, false>;
template [[host_name("kernel_hc_streams_read_n4_f32")]]       kernel kernel_hc_streams_t kernel_hc_streams_impl<4, false>;

// F == 1 : norm (no fuse)
// F == 2 : norm + mul
// F == 3 : norm + mul + add
template <typename T, short F>
kernel void kernel_norm_fuse_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x = (device const T *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    T sumft(0.0f);

    float sumf = 0.0f;

    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumft += x[i00];
    }
    sumf = dot(sumft, T(1.0f));
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean = sumf/args.ne00;

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);

    sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        y[i00] = x[i00] - mean;
        sumf += dot(y[i00], y[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float variance = sumf/args.ne00;

    const float scale = 1.0f/sqrt(variance + args.eps);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = (y[i00]*scale);
        }
        if (F == 2) {
            if (FC_norm_use_scale) {
                y[i00] = (y[i00]*scale) * args.scale;
            } else {
                y[i00] = (y[i00]*scale)*f0[i00];
            }
        }
        if (F == 3) {
            y[i00] = (y[i00]*scale)*f0[i00] + f1[i00];
        }
    }
}

typedef decltype(kernel_norm_fuse_impl<float4, 1>) kernel_norm_fuse_t;

template [[host_name("kernel_norm_f32")]]         kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 1>;
template [[host_name("kernel_norm_mul_f32")]]     kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 2>;
template [[host_name("kernel_norm_mul_add_f32")]] kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 3>;

template [[host_name("kernel_norm_f32_4")]]         kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 1>;
template [[host_name("kernel_norm_mul_f32_4")]]     kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 2>;
template [[host_name("kernel_norm_mul_add_f32_4")]] kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 3>;

// F == 1 : rms_norm (no fuse)
// F == 2 : rms_norm + mul
// F == 3 : rms_norm + mul + add
template <typename T, short F>
kernel void kernel_rms_norm_fuse_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x = (device const T *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    float sumf = 0.0f;

    // parallel sum
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/args.ne00;
    const float scale = 1.0f/sqrt(mean + args.eps);

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = (x[i00]*scale);
        }
        if (F == 2) {
            if (FC_norm_use_scale) {
                y[i00] = (x[i00]*scale) * args.scale;
            } else {
                y[i00] = (x[i00]*scale)*f0[i00];
            }
        }
        if (F == 3) {
            y[i00] = (x[i00]*scale)*f0[i00] + f1[i00];
        }
    }
}

typedef decltype(kernel_rms_norm_fuse_impl<float4, 1>) kernel_rms_norm_fuse_t;

template [[host_name("kernel_rms_norm_f32")]]         kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 1>;
template [[host_name("kernel_rms_norm_mul_f32")]]     kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 2>;
template [[host_name("kernel_rms_norm_mul_add_f32")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 3>;

template [[host_name("kernel_rms_norm_f32_4")]]         kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 1>;
template [[host_name("kernel_rms_norm_mul_f32_4")]]     kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 2>;
template [[host_name("kernel_rms_norm_mul_add_f32_4")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 3>;

#if defined(GGML_METAL_HAS_BF16)
// F == 1 : rms_norm (no fuse)
// F == 2 : rms_norm + mul, the mul operand is an F32 norm weight
// F == 3 : rms_norm + mul + add, the add operand is F32 or TA
template <typename TA, short F>
kernel void kernel_rms_norm_fuse_bf16_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const bfloat * x = (device const bfloat *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const float * f0 = (device const float *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const TA * f1 = (device const TA *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    float sumf = 0.0f;

    // parallel sum
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        const float v = (float) x[i00];
        sumf += v*v;
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/args.ne00;
    const float scale = 1.0f/sqrt(mean + args.eps);

    device bfloat * y = (device bfloat *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = bfloat((float) x[i00]*scale);
        }
        if (F == 2) {
            y[i00] = bfloat((float) x[i00]*scale*f0[i00]);
        }
        if (F == 3) {
            y[i00] = bfloat((float) x[i00]*scale*f0[i00] + (float) f1[i00]);
        }
    }
}

typedef decltype(kernel_rms_norm_fuse_bf16_impl<float, 2>) kernel_rms_norm_fuse_bf16_t;

template [[host_name("kernel_rms_norm_bf16")]]              kernel kernel_rms_norm_fuse_bf16_t kernel_rms_norm_fuse_bf16_impl<float, 1>;
template [[host_name("kernel_rms_norm_mul_bf16")]]          kernel kernel_rms_norm_fuse_bf16_t kernel_rms_norm_fuse_bf16_impl<float, 2>;
template [[host_name("kernel_rms_norm_mul_add_bf16_f32")]]  kernel kernel_rms_norm_fuse_bf16_t kernel_rms_norm_fuse_bf16_impl<float, 3>;
template [[host_name("kernel_rms_norm_mul_add_bf16_bf16")]] kernel kernel_rms_norm_fuse_bf16_t kernel_rms_norm_fuse_bf16_impl<bfloat, 3>;
#endif

template <typename T0, typename T>
kernel void kernel_l2_norm_impl(
        constant ggml_metal_kargs_l2_norm & args,
        device const char * src0,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i03 = tgpig.z;
    const int i02 = tgpig.y;
    const int i01 = tgpig.x;

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    device const T0 * x = (device const T0 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       T  * y = (device       T  *) (dst  + i03*args.nb3  + i02*args.nb2  + i01*args.nb1);

    float sumf = 0.0f;

    // parallel sum
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float scale = 1.0f/max(sqrt(sumf), args.eps);

    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        y[i00] = x[i00] * scale;
    }
}

typedef decltype(kernel_l2_norm_impl<float, float>) kernel_l2_norm_t;

// scale each row down to an L2 norm of at most threshold, after the optional scale (broadcast over the rows)
template <typename T>
kernel void kernel_l2_clip_impl(
        constant ggml_metal_kargs_l2_clip & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const float * post,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i03 = tgpig.z;
    const int i02 = tgpig.y;
    const int i01 = tgpig.x;

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    device const T * x = (device const T *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device const T * s = (device const T *) (src1 + (i03 % args.ne13)*args.nb13 + (i02 % args.ne12)*args.nb12 + (i01 % args.ne11)*args.nb11);
    device       T * y = (device       T *) (dst  + i03*args.nb3  + i02*args.nb2  + i01*args.nb1);

    float sumf = 0.0f;

    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        const T v = args.has_scale ? x[i00]*s[i00] : x[i00];
        sumf += dot(v, v);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float p = args.has_post ? post[i03*args.ne02 + i02] : 1.0f;
    const float factor = clamp(args.threshold/(sqrt(sumf) + args.eps), 0.0f, 1.0f) * p;

    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        y[i00] = (args.has_scale ? x[i00]*s[i00] : x[i00]) * factor;
    }
}

typedef decltype(kernel_l2_clip_impl<float>) kernel_l2_clip_t;

// a threadgroup per R rows of down and a token: all its threads split each row (a row per simdgroup would walk
// 4608 elements serially), and it reduces the two norms of its token itself rather than waiting for a separate pass
template <typename T>
kernel void kernel_loop_ctrl_gate(
        constant ggml_metal_kargs_loop_ctrl_gate & args,
        device const char * src0, // down
        device const char * src1, // cur
        device const char * src2, // msg
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr int R  = 4;          // rows per threadgroup
    constexpr int NV = 2 + 2*R;    // per simdgroup: the two sums of squares, then the dots with cur and msg of each row

    const int t   = tgpig.y;
    const int r0  = tgpig.x*R;
    const int nsg = ntg.x/N_SIMDWIDTH;

    device const T * c = (device const T *) (src1 + t*args.nb11);
    device const T * m = (device const T *) (src2 + t*args.nb21);

    float acc[NV] = {0.0f};
    for (int i = tpitg.x; i < args.n; i += ntg.x) {
        const T ci = c[i];
        const T mi = m[i];
        acc[0] += dot(ci, ci);
        acc[1] += dot(mi, mi);
        for (int r = 0; r < R; r++) {
            if (r0 + r < args.rank) {
                device const T * w = (device const T *) (src0 + (r0 + r)*args.nb01);
                acc[2 + 2*r + 0] += dot(w[i],          ci);
                acc[2 + 2*r + 1] += dot(w[args.n + i], mi);
            }
        }
    }
    for (int k = 0; k < NV; k++) {
        acc[k] = simd_sum(acc[k]);
        if (tiisg == 0) {
            shmem_f32[sgitg*NV + k] = acc[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tpitg.x < R && r0 + tpitg.x < args.rank) {
        const int r = tpitg.x;
        float tot[NV] = {0.0f};
        for (int g = 0; g < nsg; g++) {
            tot[0] += shmem_f32[g*NV + 0];
            tot[1] += shmem_f32[g*NV + 1];
            tot[2] += shmem_f32[g*NV + 2 + 2*r + 0];
            tot[3] += shmem_f32[g*NV + 2 + 2*r + 1];
        }
        const float rc = 1.0f/sqrt(tot[0]*args.rn + args.eps);
        const float rm = 1.0f/sqrt(tot[1]*args.rn + args.eps);
        ((device float *) (dst + t*args.nb1))[r0 + r] = rc*tot[2] + rm*tot[3];
    }
}

typedef decltype(kernel_loop_ctrl_gate<float>) kernel_loop_ctrl_gate_t;

template [[host_name("kernel_loop_ctrl_gate_f32")]]   kernel kernel_loop_ctrl_gate_t kernel_loop_ctrl_gate<float>;
template [[host_name("kernel_loop_ctrl_gate_f32_4")]] kernel kernel_loop_ctrl_gate_t kernel_loop_ctrl_gate<float4>;

// a simdgroup per R outputs, its lanes split the rank: the weight rows are read coalesced, not a 256-byte row per thread
template <typename T>
kernel void kernel_loop_ctrl_apply(
        constant ggml_metal_kargs_loop_ctrl_apply & args,
        device const char * src0, // gate
        device const char * src1, // gain
        device const char * src2, // forget
        device const char * src3, // cur
        device const char * src4, // msg
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr int R = 4;
    const int nsg = ntg.x/N_SIMDWIDTH;
    const int i0  = (tgpig.x*nsg + sgitg)*R;
    const int t   = tgpig.y;
    if (i0 >= args.n) {
        return;
    }

    device const T * g = (device const T *) (src0 + t*args.nb01);

    float sg[R] = {0.0f};
    float sf[R] = {0.0f};
    for (int k = tiisg; k < args.rank; k += N_SIMDWIDTH) {
        const T gk = g[k];
        for (int r = 0; r < R; r++) {
            if (i0 + r < args.n) {
                sg[r] += dot(((device const T *) (src1 + (i0 + r)*args.nb11))[k], gk);
                sf[r] += dot(((device const T *) (src2 + (i0 + r)*args.nb21))[k], gk);
            }
        }
    }
    for (int r = 0; r < R; r++) {
        sg[r] = simd_sum(sg[r]);
        sf[r] = simd_sum(sf[r]);
    }

    if (tiisg < R && i0 + tiisg < args.n) {
        const int   i  = i0 + tiisg;
        const float vg = tiisg == 0 ? sg[0] : tiisg == 1 ? sg[1] : tiisg == 2 ? sg[2] : sg[3];
        const float vf = tiisg == 0 ? sf[0] : tiisg == 1 ? sf[1] : tiisg == 2 ? sf[2] : sf[3];
        const float c  = ((device const float *) (src3 + t*args.nb31))[i];
        const float m  = ((device const float *) (src4 + t*args.nb41))[i];

        // precise: the fast tanh is (e^2x - 1)/(e^2x + 1), NaN once e^2x overflows
        ((device float *) (dst + t*args.nb1))[i] = c - precise::tanh(vf)*c + precise::tanh(vg)*m;
    }
}

typedef decltype(kernel_loop_ctrl_apply<float>) kernel_loop_ctrl_apply_t;

template [[host_name("kernel_loop_ctrl_apply_f32")]]   kernel kernel_loop_ctrl_apply_t kernel_loop_ctrl_apply<float>;
template [[host_name("kernel_loop_ctrl_apply_f32_4")]] kernel kernel_loop_ctrl_apply_t kernel_loop_ctrl_apply<float4>;

// one thread per (kv position, token), looping over the heads: the bias row of its distance is read once and
// projected on r of every head directly (n_rel multiply-adds per output, no table of distances), the mask element
// is read once and the heads' outputs are written to consecutive positions of consecutive threads. The r rows of the
// token are staged in threadgroup memory (the same for every thread of the group) while they fit.
#define REL_POS_MASK_STAGE 1024 // floats of r staged per token: n_head*n_rel at most

template <typename TM, typename TD>
kernel void kernel_rel_pos_mask(
        constant ggml_metal_kargs_rel_pos_mask & args,
        device const char * src0, // mask
        device const char * src1, // bias
        device const char * src2, // r
        device const char * src3, // sinks (unused without has_sinks)
        device const char * src4, // rel_pos
        device       char * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    threadgroup float rs[REL_POS_MASK_STAGE];

    const int j  = tgpig.x*ntg.x + tpitg.x;
    const int t  = tgpig.y;   // token over the streams

    // staged r of this token, [n_head][n_rel]; the condition is the same for the whole group
    const bool staged = args.n_rel == 16 && args.n_head*args.n_rel <= REL_POS_MASK_STAGE;
    if (staged) {
        const int n = args.n_head*args.n_rel;
        for (int i = tpitg.x; i < n; i += ntg.x) {
            const int h = i/args.n_rel;
            const int k = i - h*args.n_rel;
            rs[i] = ((device const float *) (src2 + h*args.nb21 + t*args.nb22))[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (j >= args.n_kv) {
        return;
    }
    const int s  = t / args.n_ts;
    const int ts = t % args.n_ts;

    const int d = ((device const int32_t *) (src4 + t*args.nb41))[j];
    const bool in_range = d >= 0 && d < args.extent;

    device const float * bias = (device const float *) (src1 + (in_range ? d : 0)*args.nb11);

    float bv[16];
    if (staged && in_range) {
        for (int k = 0; k < 16; k++) {
            bv[k] = bias[k];
        }
    }

    const float m = ((device const TM *) (src0 + ts*args.nb01 + s*args.nb03))[j];

    device TD * out = (device TD *) (dst + ts*args.nb1 + s*args.nb3) + j;

    for (int h = 0; h < args.n_head; h++) {
        float b = 0.0f;
        if (!in_range) {
            // b stays zero
        } else if (staged) {
            threadgroup const float * rv = rs + h*16;
            for (int k = 0; k < 16; k++) {
                b += bv[k]*rv[k];
            }
        } else {
            device const float * rv = (device const float *) (src2 + h*args.nb21 + t*args.nb22);
            for (int k = 0; k < args.n_rel; k++) {
                b += bias[k]*rv[k];
            }
        }

        const float sink = args.has_sinks ? ((device const float *) src3)[t*args.n_head + h] : 0.0f;

        *((device TD *) ((device char *) out + h*args.nb2)) = (TD) (m + b - sink);
    }
}

typedef decltype(kernel_rel_pos_mask<half, half>) kernel_rel_pos_mask_t;

template [[host_name("kernel_rel_pos_mask_f16_f16")]] kernel kernel_rel_pos_mask_t kernel_rel_pos_mask<half,  half>;
template [[host_name("kernel_rel_pos_mask_f16_f32")]] kernel kernel_rel_pos_mask_t kernel_rel_pos_mask<half,  float>;
template [[host_name("kernel_rel_pos_mask_f32_f16")]] kernel kernel_rel_pos_mask_t kernel_rel_pos_mask<float, half>;
template [[host_name("kernel_rel_pos_mask_f32_f32")]] kernel kernel_rel_pos_mask_t kernel_rel_pos_mask<float, float>;

// one thread per (channel, token). With has_state one thread per channel and sequence takes the first n_lead tokens, the only ones
// that read the past, and then writes the new state: the state may be the memory of the past, and no other thread reads that
kernel void kernel_short_conv_f32(
        constant ggml_metal_kargs_short_conv & args,
        device const char * src0, // past
        device const char * src1, // cur
        device const char * src2, // weight
        device const char * src3, // dynamic (unused without has_dynamic)
        device       char * dst,
        device       char * state_dst,
        device const char * res, // residual (unused without has_res)
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int c  = tgpig.x*ntg.x + tpitg.x;
    if (c >= args.n_channels) {
        return;
    }
    const int nr = args.n_st - args.n_lead + 1; // rows of the grid per sequence
    const int s  = tgpig.y / nr;
    const int r  = tgpig.y % nr;
    const int K  = args.n_conv;

    // the tokens of this thread
    const int t0 = r == 0 ? 0 : r + args.n_lead - 1;
    const int t1 = r + args.n_lead;

    device const float * w = (device const float *) (src2 + c*args.nb21);

    // u[m]: the past for m < K - 1, then the tokens
    auto u = [&](int m) -> float {
        return m < K - 1 ? ((device const float *) (src0 + c*args.nb01 + s*args.nb02))[m]
                         : *((device const float *) (src1 + (m - (K - 1))*args.nb11 + s*args.nb12) + c);
    };

    for (int t = t0; t < t1; t++) {
        const int tt = s*args.n_st + t; // token over all sequences

        float sum = u(t + K - 1);
        for (int k = 0; k < K; k++) {
            sum += w[k]*u(t + k);
        }
        if (args.has_dynamic) {
            device const float * tap = (device const float *) (src3 + (c/args.ch_head)*args.nb31 + tt*args.nb32);
            for (int lag = 0; lag < K; lag++) {
                sum += tap[lag]*u(t + K - 1 - lag);
            }
        }
        sum *= args.scale;
        if (args.has_res) {
            sum += *((device const float *) (res + tt*args.nb_r1) + c);
        }
        *((device float *) (dst + tt*args.nb1) + c) = sum;
    }

    // in ascending order: u reads the past ahead of the column that is written
    if (args.has_state && r == 0) {
        device float * sd = (device float *) (state_dst + c*args.nb_s1 + s*args.nb_s2);
        for (int k = 0; k < K - 1; k++) {
            sd[k] = u(args.n_st + k);
        }
    }
}

kernel void kernel_conv_state_store_f32(
        constant ggml_metal_kargs_conv_state_store & args,
        device const char * src0, // past
        device const char * src1, // cur
        device       char * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int c = tgpig.x*ntg.x + tpitg.x;
    const int s = tgpig.y;
    if (c >= args.n_channels) {
        return;
    }

    device float * sd = (device float *) (dst + c*args.nb1 + s*args.nb2);
    for (int k = 0; k < args.n_cols; k++) {
        const int m = args.n_st + k;
        sd[k] = m < args.n_cols
            ? ((device const float *) (src0 + c*args.nb01 + s*args.nb02))[m]
            : *((device const float *) (src1 + (m - args.n_cols)*args.nb11 + s*args.nb12) + c);
    }
}

// two dispatches over many threadgroups (a single threadgroup per token ran the whole reduction on one core):
// scores: a threadgroup per (state, token) reduces the state's sum of squares and its dots with the queries
template <typename T>
kernel void kernel_depth_attn_scores(
        constant ggml_metal_kargs_depth_attn & args,
        device const char * src0, // cur
        device const char * src1, // query
        device const char * src2, // states (unused when n_states == 1)
        device       char * tmp,  // [n_tokens][MS][1 + MQ]
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr int MS = GGML_METAL_DEPTH_ATTN_MAX_STATES;
    constexpr int MQ = GGML_METAL_DEPTH_ATTN_MAX_QUERY;
    constexpr int NK = 1 + MQ;

    const int s   = tgpig.x;
    const int t   = tgpig.y;
    const int S   = args.n_states;
    const int Q   = args.n_query;
    const int nsg = ntg.x/N_SIMDWIDTH;

    device const T * x = s < S - 1 ? (device const T *) (src2 + t*args.nb22 + s*args.nb21)
                                   : (device const T *) (src0 + (t % args.n_cur1)*args.nb01 + (t / args.n_cur1)*args.nb02);

    float acc[NK] = {0.0f};
    for (int i = tpitg.x; i < args.n; i += ntg.x) {
        const T v = x[i];
        acc[0] += dot(v, v);
        for (int q = 0; q < Q; q++) {
            acc[1 + q] += dot(v, ((device const T *) (src1 + q*args.nb11))[i]);
        }
    }
    for (int k = 0; k < 1 + Q; k++) {
        acc[k] = simd_sum(acc[k]);
        if (tiisg == 0) {
            shmem_f32[sgitg*NK + k] = acc[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tpitg.x < 1 + Q) {
        float tot = 0.0f;
        for (int g = 0; g < nsg; g++) {
            tot += shmem_f32[g*NK + tpitg.x];
        }
        ((device float *) tmp)[(t*MS + s)*NK + tpitg.x] = tot;
    }
}

typedef decltype(kernel_depth_attn_scores<float>) kernel_depth_attn_scores_t;

template [[host_name("kernel_depth_attn_scores_f32")]]   kernel kernel_depth_attn_scores_t kernel_depth_attn_scores<float>;
template [[host_name("kernel_depth_attn_scores_f32_4")]] kernel kernel_depth_attn_scores_t kernel_depth_attn_scores<float4>;

// apply: a threadgroup per (chunk of elements, token) turns the scores into the softmax weights (each folded with
// its state's 1/rms) and writes its chunk of the weighted sums
template <typename T>
kernel void kernel_depth_attn_apply(
        constant ggml_metal_kargs_depth_attn & args,
        device const char * src0, // cur
        device const char * src2, // states (unused when n_states == 1)
        device const char * tmp,  // the scores
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr int MS = GGML_METAL_DEPTH_ATTN_MAX_STATES;
    constexpr int MQ = GGML_METAL_DEPTH_ATTN_MAX_QUERY;
    constexpr int NK = 1 + MQ;

    const int t = tgpig.y;
    const int S = args.n_states;
    const int Q = args.n_query;

    threadgroup float * wts = shmem_f32; // [S][MQ]

    if (tpitg.x < Q) {
        const int q = tpitg.x;
        device const float * sc = (device const float *) tmp + t*MS*NK;

        float rinv[MS];
        float m = -INFINITY;
        for (int s = 0; s < S; s++) {
            rinv[s] = 1.0f/sqrt(sc[s*NK]*args.rn + args.eps);
            const float l = args.scale*rinv[s]*sc[s*NK + 1 + q];
            wts[s*MQ + q] = l;
            m = max(m, l);
        }
        float sum = 0.0f;
        for (int s = 0; s < S; s++) {
            const float e = exp(wts[s*MQ + q] - m);
            wts[s*MQ + q] = e;
            sum += e;
        }
        for (int s = 0; s < S; s++) {
            wts[s*MQ + q] *= rinv[s]/sum;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int i = tgpig.x*ntg.x + tpitg.x;
    if (i >= args.n) {
        return;
    }

    T o[MQ];
    for (int q = 0; q < Q; q++) {
        o[q] = T(0.0f);
    }
    for (int s = 0; s < S; s++) {
        device const T * x = s < S - 1 ? (device const T *) (src2 + t*args.nb22 + s*args.nb21)
                                       : (device const T *) (src0 + (t % args.n_cur1)*args.nb01 + (t / args.n_cur1)*args.nb02);
        const T v = x[i];
        for (int q = 0; q < Q; q++) {
            o[q] += wts[s*MQ + q]*v;
        }
    }
    for (int q = 0; q < Q; q++) {
        ((device T *) (dst + t*args.nb2 + q*args.nb1))[i] = o[q];
    }
}

typedef decltype(kernel_depth_attn_apply<float>) kernel_depth_attn_apply_t;

template [[host_name("kernel_depth_attn_apply_f32")]]   kernel kernel_depth_attn_apply_t kernel_depth_attn_apply<float>;
template [[host_name("kernel_depth_attn_apply_f32_4")]] kernel kernel_depth_attn_apply_t kernel_depth_attn_apply<float4>;

template <typename T>
kernel void kernel_depth_attn_fused(
        constant ggml_metal_kargs_depth_attn & args,
        device const char * src0, // cur
        device const char * src1, // query
        device const char * src2, // states (unused when n_states == 1)
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr int MS = GGML_METAL_DEPTH_ATTN_MAX_STATES;
    constexpr int MQ = GGML_METAL_DEPTH_ATTN_MAX_QUERY;
    constexpr int NK = 1 + MQ;

    const int t   = tgpig.x;
    const int S   = args.n_states;
    const int Q   = args.n_query;
    const int nsg = ntg.x/N_SIMDWIDTH;

    device const T * cur_t = (device const T *) (src0 + (t % args.n_cur1)*args.nb01 + (t / args.n_cur1)*args.nb02);

    threadgroup float * partials = shmem_f32;
    threadgroup float * wts      = shmem_f32 + S*nsg*NK;

    for (int s = 0; s < S; s++) {
        device const T * x = s < S - 1 ? (device const T *) (src2 + t*args.nb22 + s*args.nb21) : cur_t;
        float acc[NK] = {0.0f};
        for (int i = tpitg.x; i < args.n; i += ntg.x) {
            const T v = x[i];
            acc[0] += dot(v, v);
            for (int q = 0; q < Q; q++) {
                acc[1 + q] += dot(v, ((device const T *) (src1 + q*args.nb11))[i]);
            }
        }
        for (int k = 0; k < 1 + Q; k++) {
            const float sk = simd_sum(acc[k]);
            if (tiisg == 0) {
                partials[(s*nsg + sgitg)*NK + k] = sk;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tpitg.x < Q) {
        const int q = tpitg.x;
        float rinv[MS];
        float m = -INFINITY;
        for (int s = 0; s < S; s++) {
            float ss = 0.0f;
            float sq = 0.0f;
            for (int g = 0; g < nsg; g++) {
                ss += partials[(s*nsg + g)*NK + 0];
                sq += partials[(s*nsg + g)*NK + 1 + q];
            }
            rinv[s] = 1.0f/sqrt(ss*args.rn + args.eps);
            const float l = args.scale*rinv[s]*sq;
            wts[s*MQ + q] = l;
            m = max(m, l);
        }
        float sum = 0.0f;
        for (int s = 0; s < S; s++) {
            const float e = exp(wts[s*MQ + q] - m);
            wts[s*MQ + q] = e;
            sum += e;
        }
        for (int s = 0; s < S; s++) {
            wts[s*MQ + q] *= rinv[s]/sum;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = tpitg.x; i < args.n; i += ntg.x) {
        T o[MQ];
        for (int q = 0; q < Q; q++) {
            o[q] = T(0.0f);
        }
        for (int s = 0; s < S; s++) {
            device const T * x = s < S - 1 ? (device const T *) (src2 + t*args.nb22 + s*args.nb21) : cur_t;
            const T v = x[i];
            for (int q = 0; q < Q; q++) {
                o[q] += wts[s*MQ + q]*v;
            }
        }
        for (int q = 0; q < Q; q++) {
            ((device T *) (dst + t*args.nb2 + q*args.nb1))[i] = o[q];
        }
    }
}

typedef decltype(kernel_depth_attn_fused<float>) kernel_depth_attn_fused_t;

template [[host_name("kernel_depth_attn_fused_f32")]]   kernel kernel_depth_attn_fused_t kernel_depth_attn_fused<float>;
template [[host_name("kernel_depth_attn_fused_f32_4")]] kernel kernel_depth_attn_fused_t kernel_depth_attn_fused<float4>;

template [[host_name("kernel_l2_clip_f32")]]   kernel kernel_l2_clip_t kernel_l2_clip_impl<float>;
template [[host_name("kernel_l2_clip_f32_4")]] kernel kernel_l2_clip_t kernel_l2_clip_impl<float4>;

template [[host_name("kernel_l2_norm_f32_f32")]]   kernel kernel_l2_norm_t kernel_l2_norm_impl<float,  float>;
template [[host_name("kernel_l2_norm_f32_f32_4")]] kernel kernel_l2_norm_t kernel_l2_norm_impl<float4, float4>;

constant bool FC_group_norm_flat [[function_constant(FC_GROUP_NORM + 0)]];

kernel void kernel_group_norm_f32(
        constant ggml_metal_kargs_group_norm & args,
        device const char * src0,
        device       char * dst,
        threadgroup float  * buf [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int64_t ne00 = args.ne00;
    const int64_t ne01 = args.ne01;
    const int64_t ne02 = args.ne02;

    const int64_t ngrp = args.ngrp;

    const int64_t i03 = tgpig.z; // batch index
    const int64_t ig  = tgpig.x; // group index

    const int64_t cpg = (ne02 + ngrp - 1)/ngrp;

    const int64_t c0 =  ig*cpg;
    const int64_t c1 = (c0 + cpg < ne02) ? c0 + cpg : ne02;

    const int64_t npf  = ne00*ne01;      // elements per channel
    const int64_t gs   = npf*(c1 - c0);  // elements in this group

    device const char * x03 = src0 + i03*args.nb03 + c0*args.nb02;
    device       char * y03 = dst  + i03*args.nb3  + c0*args.nb2;

    float tmp = 0.0f; // partial sum for thread in warp

    if (FC_group_norm_flat) {
        device const float * x = (device const float *) x03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            tmp += x[e];
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            tmp += *(device const float *)(x03 + (i02 - c0)*args.nb02 + i01*args.nb01 + i00*sizeof(float));
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    tmp = simd_sum(tmp);
    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        tmp = buf[tiisg];
        tmp = simd_sum(tmp);
    }

    const float mean = tmp / gs;
    tmp = 0.0f;

    if (FC_group_norm_flat) {
        device const float * x = (device const float *) x03;
        device       float * y = (device       float *) y03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const float xi = x[e] - mean;
            y[e] = xi;
            tmp += xi*xi;
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            const float xi = *(device const float *)(x03 + (i02 - c0)*args.nb02 + i01*args.nb01 + i00*sizeof(float)) - mean;

            *(device float *)(y03 + (i02 - c0)*args.nb2 + i01*args.nb1 + i00*sizeof(float)) = xi;

            tmp += xi*xi;
        }
    }

    tmp = simd_sum(tmp);
    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        tmp = buf[tiisg];
        tmp = simd_sum(tmp);
    }

    const float variance = tmp / gs;
    const float scale = 1.0f/sqrt(variance + args.eps);

    if (FC_group_norm_flat) {
        device float * y = (device float *) y03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            y[e] *= scale;
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            *(device float *)(y03 + (i02 - c0)*args.nb2 + i01*args.nb1 + i00*sizeof(float)) *= scale;
        }
    }
}

// RMS_NORM + MUL_MAT for a few rows (a decode token, or the tokens of a speculative verification step, up to 8):
// dst[r][n] = sum_k x[r][k]*w[n][k] / sqrt(mean(x[r]^2) + eps), w f16 [N, K]
// (the DeepSeek-V4 hyper-connection mixes, K = 16384, N = 24). Found by a Mirage superoptimizer
// search: split K over K/256 threadgroups of 32 simdgroups; every threadgroup computes the sum of
// squares over the whole row itself (no cross-threadgroup wait), simdgroup n takes the dot of its
// 256-wide slice with row n, and the last threadgroup to finish sums the partials. One dispatch
// instead of a single-threadgroup norm followed by a 24-row mat-vec.
kernel void kernel_rms_norm_mul_mv_f16_f32(
        constant ggml_metal_kargs_rms_norm_mul_mv & args,
        device const char  * src0,
        device const float * x,
        coherent(device) device float * part, // [nrows, K/256, N] partials
        device       float * dst,
        device atomic_uint * cnt,             // 0 on entry, left at 0
        uint2  tgpig[[threadgroup_position_in_grid]],
        uint2  ntg2 [[threadgroups_per_grid]],
        ushort tpitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    threadgroup float sred[32];
    threadgroup float sscale;
    threadgroup bool  slast;

    const int K = args.ne00;
    const int N = args.ne01;

    // one threadgroup per (256-wide slice of K, row of x)
    const int row = tgpig.y;
    const int ngx = ntg2.x;
    const uint ntg = ngx*ntg2.y;

    x += (int64_t) row*K;

    float ss = 0.0f;
    for (int i = 4*tpitg; i < K; i += 4*1024) {
        ss += length_squared(*(device const float4 *) (x + i));
    }
    ss = simd_sum(ss);
    if (tiisg == 0) {
        sred[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        const float v = simd_sum(sred[tiisg]);
        if (tiisg == 0) {
            sscale = 1.0f/sqrt(v/K + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int k0 = 256*tgpig.x;
    if (sgitg < N) {
        device const half * w = (device const half *) (src0 + sgitg*args.nb01) + k0;
        float acc = 0.0f;
        for (int i = 4*tiisg; i < 256; i += 4*32) {
            acc += dot(*(device const float4 *) (x + k0 + i), float4(*(device const half4 *) (w + i)));
        }
        acc = simd_sum(acc);
        if (tiisg == 0) {
            part[((int64_t) row*ngx + tgpig.x)*N + sgitg] = acc*sscale;
        }
    }

    threadgroup_barrier(mem_flags::mem_device);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tpitg == 0) {
        slast = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed) == ntg - 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!slast) {
        return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    // the last threadgroup of the grid merges the partials of every row
    if (sgitg < N) {
        for (int r = 0; r < args.nrows; ++r) {
            float acc = 0.0f;
            for (int g = tiisg; g < ngx; g += 32) {
                acc += part[((int64_t) r*ngx + g)*N + sgitg];
            }
            acc = simd_sum(acc);
            if (tiisg == 0) {
                dst[(int64_t) r*N + sgitg] = acc;
            }
        }
    }
    if (tpitg == 0) {
        atomic_store_explicit(cnt, 0u, memory_order_relaxed);
    }
}
