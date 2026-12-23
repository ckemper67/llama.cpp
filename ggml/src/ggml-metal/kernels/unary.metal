#include "common.h"

constant short FC_unary_op [[function_constant(FC_UNARY + 0)]];
constant bool  FC_unary_cnt[[function_constant(FC_UNARY + 1)]];
// ops 2 to 5 of a fused chain of element-wise ops, 0: none
constant short FC_unary_op1[[function_constant(FC_UNARY + 2)]];
constant short FC_unary_op2[[function_constant(FC_UNARY + 3)]];
constant short FC_unary_op3[[function_constant(FC_UNARY + 4)]];
constant short FC_unary_op4[[function_constant(FC_UNARY + 5)]];

template <typename T, typename U>
inline constexpr T ggml_metal_unary_cast(U x) {
    return (T) x;
}

#if defined(GGML_METAL_HAS_BF16)
// MSL has no C-style cast from float vectors to bfloat vectors
template <>
inline bfloat4 ggml_metal_unary_cast<bfloat4, float4>(float4 x) {
    return bfloat4(bfloat(x[0]), bfloat(x[1]), bfloat(x[2]), bfloat(x[3]));
}

template <>
inline bfloat4 ggml_metal_unary_cast<bfloat4, float>(float x) {
    return bfloat4(bfloat(x), bfloat(x), bfloat(x), bfloat(x));
}
#endif

template <typename T>
inline T ggml_metal_log1p(T x) {
    const T y = x / (T(2.0f) + x);
    const T y2 = y * y;
    T p = T(1.0f / 13.0f);
    p = p * y2 + T(1.0f / 11.0f);
    p = p * y2 + T(1.0f / 9.0f);
    p = p * y2 + T(1.0f / 7.0f);
    p = p * y2 + T(1.0f / 5.0f);
    p = p * y2 + T(1.0f / 3.0f);
    p = p * y2 + T(1.0f);
    const T s = T(2.0f) * y * p;
    const T l = precise::log(T(1.0f) + x);
    const auto in_series = (x >= T(-0.5f)) & (x <= T(1.0f));
    const auto tiny = fabs(x) < T(2.5e-38f);
    const T r = select(l, s, in_series);
    return select(r, x, tiny);
}

// exp(x) - 1, accurate as x -> 0
template <typename T>
inline T ggml_metal_expm1(T x) {
    T p = T(1.0f / 40320.0f);
    p = p * x + T(1.0f / 5040.0f);
    p = p * x + T(1.0f / 720.0f);
    p = p * x + T(1.0f / 120.0f);
    p = p * x + T(1.0f / 24.0f);
    p = p * x + T(1.0f / 6.0f);
    p = p * x + T(1.0f / 2.0f);
    p = p * x + T(1.0f);
    const T s = x * p;
    const T e = precise::exp(x) - T(1.0f);
    return select(e, s, fabs(x) <= T(0.5f));
}

// op is a function constant at every call, so only one branch is left in a pipeline
template <typename TC>
inline TC ggml_metal_unary_apply(short op, TC x, constant ggml_metal_kargs_unary & args, float scale, float bias) {
    if (op == OP_UNARY_NUM_SCALE) {
        return scale * x + bias;
    }

    if (op == OP_UNARY_NUM_FILL) {
        return TC(args.val);
    }

    if (op == OP_UNARY_NUM_CLAMP) {
        return clamp(x, args.min, args.max);
    }

    if (op == OP_UNARY_NUM_SQR) {
        return x * x;
    }

    if (op == OP_UNARY_NUM_SQRT) {
        return sqrt(x);
    }

    if (op == OP_UNARY_NUM_SIN) {
        return sin(x);
    }

    if (op == OP_UNARY_NUM_COS) {
        return cos(x);
    }

    if (op == OP_UNARY_NUM_LOG) {
        return log(x);
    }

    if (op == OP_UNARY_NUM_LEAKY_RELU) {
        return TC(x > 0)*x + TC(x <= 0)*(x * args.slope);
    }

    if (op == OP_UNARY_NUM_TANH) {
        return precise::tanh(x);
    }

    if (op == OP_UNARY_NUM_RELU) {
        return fmax(0, x);
    }

    if (op == OP_UNARY_NUM_SIGMOID) {
        return 1 / (1 + exp(-x));
    }

    if (op == OP_UNARY_NUM_GELU) {
        return 0.5*x*(1 + precise::tanh(SQRT_2_OVER_PI*x*(1 + GELU_COEF_A*x*x)));
    }

    if (op == OP_UNARY_NUM_GELU_ERF) {
        return 0.5*x*(1 + erf_approx(SQRT_2_INV*x));
    }

    if (op == OP_UNARY_NUM_GELU_QUICK) {
        return x * (1/(1 + exp(GELU_QUICK_COEF*x)));
    }

    if (op == OP_UNARY_NUM_SILU) {
        return x / (1 + exp(-x));
    }

    if (op == OP_UNARY_NUM_ELU) {
        return select(ggml_metal_expm1(x), x, x > TC(0.0f));
    }

    if (op == OP_UNARY_NUM_NEG) {
        return -x;
    }

    if (op == OP_UNARY_NUM_ABS) {
        return fabs(x);
    }

    if (op == OP_UNARY_NUM_SGN) {
        return TC(x > 0) - TC(x < 0);
    }

    if (op == OP_UNARY_NUM_STEP) {
        return TC(x > 0);
    }

    if (op == OP_UNARY_NUM_HARDSWISH) {
        return x * fmax(0, fmin(1, x/6 + 0.5));
    }

    if (op == OP_UNARY_NUM_HARDSIGMOID) {
        return fmax(0, fmin(1, x/6 + 0.5));
    }

    if (op == OP_UNARY_NUM_EXP) {
        return exp(x);
    }

    if (op == OP_UNARY_NUM_SOFTPLUS) {
        return select(ggml_metal_log1p(precise::exp(x)), x, x > TC(20.0f));
    }

    if (op == OP_UNARY_NUM_EXPM1) {
        return ggml_metal_expm1(x);
    }

    if (op == OP_UNARY_NUM_FLOOR) {
        return floor(x);
    }

    if (op == OP_UNARY_NUM_CEIL) {
        return ceil(x);
    }

    if (op == OP_UNARY_NUM_ROUND) {
        return round(x);
    }

    if (op == OP_UNARY_NUM_TRUNC) {
        return trunc(x);
    }

    if (op == OP_UNARY_NUM_XIELU) {
        const TC xi      = x;
        const TC gate    = TC(xi > TC(0.0f));
        const TC clamped = fmin(xi, TC(args.val));
        const TC y_pos   = TC(scale) * xi * xi + TC(bias) * xi;
        const TC y_neg   = (ggml_metal_expm1(clamped) - xi) * TC(args.slope) + TC(bias) * xi;
        return gate * y_pos + (TC(1.0f) - gate) * y_neg;
    }

    return x;
}

template <typename T0, typename T, typename TC>
kernel void kernel_unary_impl(
        constant ggml_metal_kargs_unary & args,
        device const char * src0,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
#define FC_OP  FC_unary_op
#define FC_CNT FC_unary_cnt

    device const T0 * src0_ptr;
    device       T  * dst_ptr;

    int i0;

    if (FC_CNT) {
        i0 = tgpig.x*ntg.x + tpitg.x;

        src0_ptr = (device const T0 *) (src0);
        dst_ptr  = (device       T  *) (dst);
    } else {
        const int i03 = tgpig.z;
        const int i02 = tgpig.y;
        const int k0  = tgpig.x/args.ne01;
        const int i01 = tgpig.x - k0*args.ne01;

        i0 = k0*ntg.x + tpitg.x;

        src0_ptr = (device const T0 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
        dst_ptr  = (device       T  *) (dst  + i03*args.nb3  + i02*args.nb2  + i01*args.nb1 );
    }

    {
        //threadgroup_barrier(mem_flags::mem_none);

        if (!FC_CNT) {
            if (i0 >= args.ne0) {
                return;
            }
        } else {
            if (i0 >= args.ne00*args.ne01*args.ne02*args.ne03) {
                return;
            }
        }

        const TC x = (TC) src0_ptr[i0];

        TC y = ggml_metal_unary_apply<TC>(FC_OP, x, args, args.scale, args.bias);

        // the following ops of a fused chain
        if (FC_unary_op1 != 0) {
            y = ggml_metal_unary_apply<TC>(FC_unary_op1, y, args, args.chain[0], args.chain[1]);
        }
        if (FC_unary_op2 != 0) {
            y = ggml_metal_unary_apply<TC>(FC_unary_op2, y, args, args.chain[2], args.chain[3]);
        }
        if (FC_unary_op3 != 0) {
            y = ggml_metal_unary_apply<TC>(FC_unary_op3, y, args, args.chain[4], args.chain[5]);
        }
        if (FC_unary_op4 != 0) {
            y = ggml_metal_unary_apply<TC>(FC_unary_op4, y, args, args.chain[6], args.chain[7]);
        }

        dst_ptr[i0] = ggml_metal_unary_cast<T>(y);
    }

#undef FC_OP
#undef FC_CNT
}

typedef decltype(kernel_unary_impl<float, float, float>) kernel_unary_t;

template [[host_name("kernel_unary_f32_f32")]]   kernel kernel_unary_t kernel_unary_impl<float,  float,  float>;
template [[host_name("kernel_unary_f32_f32_4")]] kernel kernel_unary_t kernel_unary_impl<float4, float4, float4>;
template [[host_name("kernel_unary_f16_f16")]]   kernel kernel_unary_t kernel_unary_impl<half,   half,   float>;
template [[host_name("kernel_unary_f16_f16_4")]] kernel kernel_unary_t kernel_unary_impl<half4,  half4,  float4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_unary_bf16_bf16")]]   kernel kernel_unary_t kernel_unary_impl<bfloat,  bfloat,  float>;
template [[host_name("kernel_unary_bf16_bf16_4")]] kernel kernel_unary_t kernel_unary_impl<bfloat4, bfloat4, float4>;
#endif

kernel void kernel_silu_back_f32(
        constant ggml_metal_kargs_silu_back & args,
        device const float * dy,
        device const float * x,
        device       float * dx,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.ne) {
        return;
    }

    const float s = 1.0f / (1.0f + exp(-x[gid]));
    dx[gid] = dy[gid] * s * (1.0f + x[gid] * (1.0f - s));
}

template<typename T>
kernel void kernel_reglu(
        constant ggml_metal_kargs_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint2 tgpig[[threadgroup_position_in_grid]],
        uint2 tpitg[[thread_position_in_threadgroup]],
        uint2   ntg[[threads_per_threadgroup]],
        uint2  ntgs[[threadgroups_per_grid]]) {
    device const T * src0_row = (device const T *) ((device const char *) src0 + tgpig.y*args.nb01) + args.i00;
    device const T * src1_row = (device const T *) ((device const char *) src1 + tgpig.y*args.nb11) + args.i10;
    device       T * dst_row  = (device       T *) ((device       char *) dst  + tgpig.y*args.nb1);

    for (int i0 = tgpig.x*ntg.x + tpitg.x; i0 < args.ne0; i0 += ntg.x*ntgs.x) {
        const float x0 = src0_row[i0];
        const float x1 = src1_row[i0];

        dst_row[i0] = (T)(x0*x1*(x0 > 0.0f));
    }
}

typedef decltype(kernel_reglu<float>) kernel_reglu_t;

template [[host_name("kernel_reglu_f32")]] kernel kernel_reglu_t kernel_reglu<float>;
template [[host_name("kernel_reglu_f16")]] kernel kernel_reglu_t kernel_reglu<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_reglu_bf16")]] kernel kernel_reglu_t kernel_reglu<bfloat>;
#endif

template<typename T>
kernel void kernel_geglu(
        constant ggml_metal_kargs_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint2 tgpig[[threadgroup_position_in_grid]],
        uint2 tpitg[[thread_position_in_threadgroup]],
        uint2   ntg[[threads_per_threadgroup]],
        uint2  ntgs[[threadgroups_per_grid]]) {
    device const T * src0_row = (device const T *) ((device const char *) src0 + tgpig.y*args.nb01) + args.i00;
    device const T * src1_row = (device const T *) ((device const char *) src1 + tgpig.y*args.nb11) + args.i10;
    device       T * dst_row  = (device       T *) ((device       char *) dst  + tgpig.y*args.nb1);

    for (int i0 = tgpig.x*ntg.x + tpitg.x; i0 < args.ne0; i0 += ntg.x*ntgs.x) {
        const float x0 = src0_row[i0];
        const float x1 = src1_row[i0];

        const float gelu = 0.5f*x0*(1.0f + precise::tanh(SQRT_2_OVER_PI*x0*(1.0f + GELU_COEF_A*x0*x0)));

        dst_row[i0] = (T)(gelu*x1);
    }
}

typedef decltype(kernel_geglu<float>) kernel_geglu_t;

template [[host_name("kernel_geglu_f32")]] kernel kernel_geglu_t kernel_geglu<float>;
template [[host_name("kernel_geglu_f16")]] kernel kernel_geglu_t kernel_geglu<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_geglu_bf16")]] kernel kernel_geglu_t kernel_geglu<bfloat>;
#endif

template<typename T>
kernel void kernel_swiglu(
        constant ggml_metal_kargs_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint2 tgpig[[threadgroup_position_in_grid]],
        uint2 tpitg[[thread_position_in_threadgroup]],
        uint2   ntg[[threads_per_threadgroup]],
        uint2  ntgs[[threadgroups_per_grid]]) {
    device const T * src0_row = (device const T *) ((device const char *) src0 + tgpig.y*args.nb01) + args.i00;
    device const T * src1_row = (device const T *) ((device const char *) src1 + tgpig.y*args.nb11) + args.i10;
    device       T * dst_row  = (device       T *) ((device       char *) dst  + tgpig.y*args.nb1);

    for (int i0 = tgpig.x*ntg.x + tpitg.x; i0 < args.ne0; i0 += ntg.x*ntgs.x) {
        const float x0 = src0_row[i0];
        const float x1 = src1_row[i0];

        const float silu = x0 / (1.0f + exp(-x0));

        dst_row[i0] = (T)(silu*x1);
    }
}

typedef decltype(kernel_swiglu<float>) kernel_swiglu_t;

template [[host_name("kernel_swiglu_f32")]] kernel kernel_swiglu_t kernel_swiglu<float>;
template [[host_name("kernel_swiglu_f16")]] kernel kernel_swiglu_t kernel_swiglu<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_swiglu_bf16")]] kernel kernel_swiglu_t kernel_swiglu<bfloat>;
#endif

template<typename T>
kernel void kernel_swiglu_oai(
        constant ggml_metal_kargs_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint2 tgpig[[threadgroup_position_in_grid]],
        uint2 tpitg[[thread_position_in_threadgroup]],
        uint2   ntg[[threads_per_threadgroup]],
        uint2  ntgs[[threadgroups_per_grid]]) {
    device const T * src0_row = (device const T *) ((device const char *) src0 + tgpig.y*args.nb01) + args.i00;
    device const T * src1_row = (device const T *) ((device const char *) src1 + tgpig.y*args.nb11) + args.i10;
    device       T * dst_row  = (device       T *) ((device       char *) dst  + tgpig.y*args.nb1);

    for (int i0 = tgpig.x*ntg.x + tpitg.x; i0 < args.ne0; i0 += ntg.x*ntgs.x) {
        float x0 = src0_row[i0];
        float x1 = src1_row[i0];

        x0 = min(x0, args.limit);
        x1 = max(min(x1, args.limit), -args.limit);

        float out_glu = x0 / (1.0f + exp(-x0 * args.alpha));
        out_glu = out_glu * (1.0f + x1);

        dst_row[i0] = (T)out_glu;
    }
}

typedef decltype(kernel_swiglu_oai<float>) kernel_swiglu_oai_t;

template<typename T>
kernel void kernel_sigmoid(
        constant ggml_metal_kargs_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint2 tgpig[[threadgroup_position_in_grid]],
        uint2 tpitg[[thread_position_in_threadgroup]],
        uint2   ntg[[threads_per_threadgroup]],
        uint2  ntgs[[threadgroups_per_grid]]) {
    device const T * src0_row = (device const T *) ((device const char *) src0 + tgpig.y*args.nb01) + args.i00;
    device const T * src1_row = (device const T *) ((device const char *) src1 + tgpig.y*args.nb11) + args.i10;
    device       T * dst_row  = (device       T *) ((device       char *) dst  + tgpig.y*args.nb1);

    for (int i0 = tgpig.x*ntg.x + tpitg.x; i0 < args.ne0; i0 += ntg.x*ntgs.x) {
        dst_row[i0] = (T) (float(src1_row[i0])/(1.0f + exp(-float(src0_row[i0]))));
    }
}

typedef decltype(kernel_sigmoid<float>) kernel_sigmoid_glu_t;

template [[host_name("kernel_sigmoid_f32")]] kernel kernel_sigmoid_glu_t kernel_sigmoid<float>;
template [[host_name("kernel_sigmoid_f16")]] kernel kernel_sigmoid_glu_t kernel_sigmoid<half>;

// situ: alpha = beta, limit = the linear beta (<= 0: the up input as is)
template<typename T>
kernel void kernel_situ(
        constant ggml_metal_kargs_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const float * scale,
        device const char  * ids,
        uint2 tgpig[[threadgroup_position_in_grid]],
        uint2 tpitg[[thread_position_in_threadgroup]],
        uint2   ntg[[threads_per_threadgroup]],
        uint2  ntgs[[threadgroups_per_grid]]) {
    device const T * src0_row = (device const T *) ((device const char *) src0 + tgpig.y*args.nb01) + args.i00;
    device const T * src1_row = (device const T *) ((device const char *) src1 + tgpig.y*args.nb11) + args.i10;
    device       T * dst_row  = (device       T *) ((device       char *) dst  + tgpig.y*args.nb1);

    float s = 1.0f;
    if (args.has_ids) {
        const uint e = tgpig.y % (uint) args.ne1;
        const uint t = tgpig.y / (uint) args.ne1;
        const int32_t id = ((device const int32_t *) (ids + t*args.nb31))[e];
        s = scale[id];
    } else if (args.row_scale) {
        s = scale[tgpig.y];
    }

    for (int i0 = tgpig.x*ntg.x + tpitg.x; i0 < args.ne0; i0 += ntg.x*ntgs.x) {
        const float g = s*float(src0_row[i0]);
        const float u = args.limit > 0.0f ? args.limit*precise::tanh(s*float(src1_row[i0])/args.limit) : s*float(src1_row[i0]);

        dst_row[i0] = (T) (args.alpha*precise::tanh(g/args.alpha)/(1.0f + exp(-g)) * u);
    }
}

typedef decltype(kernel_situ<float>) kernel_situ_t;

template [[host_name("kernel_situ_f32")]] kernel kernel_situ_t kernel_situ<float>;
template [[host_name("kernel_situ_f16")]] kernel kernel_situ_t kernel_situ<half>;

template [[host_name("kernel_swiglu_oai_f32")]] kernel kernel_swiglu_oai_t kernel_swiglu_oai<float>;
template [[host_name("kernel_swiglu_oai_f16")]] kernel kernel_swiglu_oai_t kernel_swiglu_oai<half>;

template<typename T>
kernel void kernel_swiglu_clamp(
        constant ggml_metal_kargs_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint2 tgpig[[threadgroup_position_in_grid]],
        uint2 tpitg[[thread_position_in_threadgroup]],
        uint2   ntg[[threads_per_threadgroup]],
        uint2  ntgs[[threadgroups_per_grid]]) {
    device const T * src0_row = (device const T *) ((device const char *) src0 + tgpig.y*args.nb01) + args.i00;
    device const T * src1_row = (device const T *) ((device const char *) src1 + tgpig.y*args.nb11) + args.i10;
    device       T * dst_row  = (device       T *) ((device       char *) dst  + tgpig.y*args.nb1);

    for (int i0 = tgpig.x*ntg.x + tpitg.x; i0 < args.ne0; i0 += ntg.x*ntgs.x) {
        const float gate = min((float) src0_row[i0], args.limit);
        const float up = clamp((float) src1_row[i0], -args.limit, args.limit);

        dst_row[i0] = (T)(gate / (1.0f + exp(-gate)) * up);
    }
}

typedef decltype(kernel_swiglu_clamp<float>) kernel_swiglu_clamp_t;

template [[host_name("kernel_swiglu_clamp_f32")]] kernel kernel_swiglu_clamp_t kernel_swiglu_clamp<float>;
template [[host_name("kernel_swiglu_clamp_f16")]] kernel kernel_swiglu_clamp_t kernel_swiglu_clamp<half>;

template<typename T>
kernel void kernel_geglu_erf(
        constant ggml_metal_kargs_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint2 tgpig[[threadgroup_position_in_grid]],
        uint2 tpitg[[thread_position_in_threadgroup]],
        uint2   ntg[[threads_per_threadgroup]],
        uint2  ntgs[[threadgroups_per_grid]]) {
    device const T * src0_row = (device const T *) ((device const char *) src0 + tgpig.y*args.nb01) + args.i00;
    device const T * src1_row = (device const T *) ((device const char *) src1 + tgpig.y*args.nb11) + args.i10;
    device       T * dst_row  = (device       T *) ((device       char *) dst  + tgpig.y*args.nb1);

    for (int i0 = tgpig.x*ntg.x + tpitg.x; i0 < args.ne0; i0 += ntg.x*ntgs.x) {
        const float x0 = src0_row[i0];
        const float x1 = src1_row[i0];

        const float gelu_erf = 0.5f*x0*(1.0f+erf_approx<float>(x0*SQRT_2_INV));

        dst_row[i0] = (T)(gelu_erf*x1);
    }
}

typedef decltype(kernel_geglu_erf<float>) kernel_geglu_erf_t;

template [[host_name("kernel_geglu_erf_f32")]] kernel kernel_geglu_erf_t kernel_geglu_erf<float>;
template [[host_name("kernel_geglu_erf_f16")]] kernel kernel_geglu_erf_t kernel_geglu_erf<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_geglu_erf_bf16")]] kernel kernel_geglu_erf_t kernel_geglu_erf<bfloat>;
#endif

template<typename T>
kernel void kernel_geglu_quick(
        constant ggml_metal_kargs_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint2 tgpig[[threadgroup_position_in_grid]],
        uint2 tpitg[[thread_position_in_threadgroup]],
        uint2   ntg[[threads_per_threadgroup]],
        uint2  ntgs[[threadgroups_per_grid]]) {
    device const T * src0_row = (device const T *) ((device const char *) src0 + tgpig.y*args.nb01) + args.i00;
    device const T * src1_row = (device const T *) ((device const char *) src1 + tgpig.y*args.nb11) + args.i10;
    device       T * dst_row  = (device       T *) ((device       char *) dst  + tgpig.y*args.nb1);

    for (int i0 = tgpig.x*ntg.x + tpitg.x; i0 < args.ne0; i0 += ntg.x*ntgs.x) {
        const float x0 = src0_row[i0];
        const float x1 = src1_row[i0];

        const float gelu_quick = x0*(1.0f/(1.0f+exp(GELU_QUICK_COEF*x0)));

        dst_row[i0] = (T)(gelu_quick*x1);
    }
}

typedef decltype(kernel_geglu_quick<float>) kernel_geglu_quick_t;

template [[host_name("kernel_geglu_quick_f32")]] kernel kernel_geglu_quick_t kernel_geglu_quick<float>;
template [[host_name("kernel_geglu_quick_f16")]] kernel kernel_geglu_quick_t kernel_geglu_quick<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_geglu_quick_bf16")]] kernel kernel_geglu_quick_t kernel_geglu_quick<bfloat>;
#endif
