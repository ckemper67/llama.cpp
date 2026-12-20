#include "common.h"

constant short FC_unary_op [[function_constant(FC_UNARY + 0)]];
constant bool  FC_unary_cnt[[function_constant(FC_UNARY + 1)]];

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

        if (FC_OP == OP_UNARY_NUM_SCALE) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(args.scale * x + args.bias);
        }

        if (FC_OP == OP_UNARY_NUM_FILL) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(args.val);
        }

        if (FC_OP == OP_UNARY_NUM_CLAMP) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(clamp(x, args.min, args.max));
        }

        if (FC_OP == OP_UNARY_NUM_SQR) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(x * x);
        }

        if (FC_OP == OP_UNARY_NUM_SQRT) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(sqrt(x));
        }

        if (FC_OP == OP_UNARY_NUM_SIN) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(sin(x));
        }

        if (FC_OP == OP_UNARY_NUM_COS) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(cos(x));
        }

        if (FC_OP == OP_UNARY_NUM_LOG) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(log(x));
        }

        if (FC_OP == OP_UNARY_NUM_LEAKY_RELU) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(TC(x > 0)*x + TC(x <= 0)*(x * args.slope));
        }

        if (FC_OP == OP_UNARY_NUM_TANH) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(precise::tanh(x));
        }

        if (FC_OP == OP_UNARY_NUM_RELU) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(fmax(0, x));
        }

        if (FC_OP == OP_UNARY_NUM_SIGMOID) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(1 / (1 + exp(-x)));
        }

        if (FC_OP == OP_UNARY_NUM_GELU) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(0.5*x*(1 + precise::tanh(SQRT_2_OVER_PI*x*(1 + GELU_COEF_A*x*x))));
        }

        if (FC_OP == OP_UNARY_NUM_GELU_ERF) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(0.5*x*(1 + erf_approx(SQRT_2_INV*x)));
        }

        if (FC_OP == OP_UNARY_NUM_GELU_QUICK) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(x * (1/(1 + exp(GELU_QUICK_COEF*x))));
        }

        if (FC_OP == OP_UNARY_NUM_SILU) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(x / (1 + exp(-x)));
        }

        if (FC_OP == OP_UNARY_NUM_ELU) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(select(ggml_metal_expm1(x), x, x > TC(0.0f)));
        }

        if (FC_OP == OP_UNARY_NUM_NEG) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(-x);
        }

        if (FC_OP == OP_UNARY_NUM_ABS) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(fabs(x));
        }

        if (FC_OP == OP_UNARY_NUM_SGN) {
            dst_ptr[i0] = T(x > 0) - T(x < 0);
        }

        if (FC_OP == OP_UNARY_NUM_STEP) {
            dst_ptr[i0] = T(x > 0);
        }

        if (FC_OP == OP_UNARY_NUM_HARDSWISH) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(x * fmax(0, fmin(1, x/6 + 0.5)));
        }

        if (FC_OP == OP_UNARY_NUM_HARDSIGMOID) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(fmax(0, fmin(1, x/6 + 0.5)));
        }

        if (FC_OP == OP_UNARY_NUM_EXP) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(exp(x));
        }

        if (FC_OP == OP_UNARY_NUM_SOFTPLUS) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(select(ggml_metal_log1p(precise::exp(x)), x, x > TC(20.0f)));
        }

        if (FC_OP == OP_UNARY_NUM_EXPM1) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(ggml_metal_expm1(x));
        }

        if (FC_OP == OP_UNARY_NUM_FLOOR) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(floor(x));
        }

        if (FC_OP == OP_UNARY_NUM_CEIL) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(ceil(x));
        }

        if (FC_OP == OP_UNARY_NUM_ROUND) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(round(x));
        }

        if (FC_OP == OP_UNARY_NUM_TRUNC) {
            dst_ptr[i0] = ggml_metal_unary_cast<T>(trunc(x));
        }

        if (FC_OP == OP_UNARY_NUM_XIELU) {
            const TC xi      = x;
            const TC gate    = TC(xi > TC(0.0f));
            const TC clamped = fmin(xi, TC(args.val));
            const TC y_pos   = TC(args.scale) * xi * xi + TC(args.bias) * xi;
            const TC y_neg   = (ggml_metal_expm1(clamped) - xi) * TC(args.slope) + TC(args.bias) * xi;
            dst_ptr[i0] = ggml_metal_unary_cast<T>(gate * y_pos + (TC(1.0f) - gate) * y_neg);
        }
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

// DeepSeek-V4 hyper-connection gate, MUL + ADD + SIGMOID + SCALE fused: y = s*sigmoid(x*a + b) + c,
// a a scalar, b one value per column; x rows may be strided (slices of the mixes), y is contiguous
kernel void kernel_dsv4_hc_gate(
        constant ggml_metal_kargs_hc_gate & args,
        device const char  * x,
        device const float * a,
        device const float * b,
        device       float * dst,
        uint tpig[[thread_position_in_grid]]) {
    if (tpig >= (uint) (args.ne0*args.ne1)) {
        return;
    }

    const int i0 = tpig % args.ne0;
    const int i1 = tpig / args.ne0;

    // no contraction: each step rounds like the separate MUL / ADD / SIGMOID / SCALE kernels
    {
#pragma clang fp contract(off)
    const float m = ((device const float *) (x + i1*args.nb01))[i0]*a[0];
    const float v = m + b[i0];
    const float g = 1 / (1 + exp(-v));

    dst[tpig] = args.s*g + args.c;
    }
}

// DeepSeek-V4 KV compressor pooling (GGML_OP_DSV4_COMP_POOL): one simdgroup per 32 columns of a block
// (adjacent lanes read adjacent columns of a pooled row); the pooled rows are resolved into
// (source, row, column offset) by the lanes, then one online-softmax pass reads each score and kv once.
// Long pools (the HCA's 128 rows) are split over the ntg.y simdgroups of a threadgroup: simdgroup s takes the
// rows s, s + ntg.y, ..., and the partial softmax states are merged in simdgroup order. With one simdgroup
// the result is the plain sequential pass.
kernel void kernel_dsv4_comp_pool_f32(
        constant ggml_metal_kargs_dsv4_comp_pool & args,
        device const char * kv_state,
        device const char * kv_cur,
        device const char * score_state,
        device const char * score_cur,
        device const int  * idxs,
        device       float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {
    threadgroup int src_row[256]; // >= 0: state row, < 0: -(cur row + 1); INT_MAX: zero row
    threadgroup int src_col[256];
    threadgroup float part_m[8][32];
    threadgroup float part_s[8][32];
    threadgroup float part_a[8][32];

    const int b      = tgpig.y;
    const int n_pool = args.overlap ? 2*args.ratio : args.ratio;
    const int ns     = ntg.y;

    for (int j = sgitg*32 + tiisg; j < n_pool; j += 32*ns) {
        const int id = args.overlap && j >= args.ratio ? idxs[args.ratio*args.n_blocks + b*args.ratio + j - args.ratio] : idxs[b*args.ratio + j];
        src_row[j] = id < args.n_state ? id : (id < args.n_state + args.n_cur ? -(id - args.n_state + 1) : INT_MAX);
        src_col[j] = args.overlap && j >= args.ratio ? args.d : 0;
    }

    if (ns == 1) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int c = tgpig.x*32 + tiisg;

    float m   = -INFINITY;
    float sum = 0.0f;
    float acc = 0.0f;

    if (c < args.d) {
        for (int j = sgitg; j < n_pool; j += ns) {
            const int r = src_row[j];
            if (r == INT_MAX) {
                continue; // zero row: kv 0, score -inf
            }
            const int col = src_col[j] + c;
            const float s = r >= 0 ? ((device const float *) (score_state + (uint64_t) r*args.nb_ss))[col]
                                   : ((device const float *) (score_cur   + (uint64_t) (-r - 1)*args.nb_sc))[col];
            const float v = r >= 0 ? ((device const float *) (kv_state + (uint64_t) r*args.nb_ks))[col]
                                   : ((device const float *) (kv_cur   + (uint64_t) (-r - 1)*args.nb_kc))[col];

            const float mn = max(m, s);
            const float f  = exp(m - mn);
            const float e  = exp(s - mn);

            sum = sum*f + e;
            acc = acc*f + v*e;
            m   = mn;
        }
    }

    if (ns > 1) {
        part_m[sgitg][tiisg] = m;
        part_s[sgitg][tiisg] = sum;
        part_a[sgitg][tiisg] = acc;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg != 0) {
            return;
        }

        m   = -INFINITY;
        sum = 0.0f;
        acc = 0.0f;
        for (int k = 0; k < ns; ++k) {
            const float mk = part_m[k][tiisg];
            if (mk == -INFINITY) {
                continue; // no rows of this simdgroup
            }
            const float mn = max(m, mk);
            const float f  = exp(m  - mn);
            const float g  = exp(mk - mn);

            sum = sum*f + part_s[k][tiisg]*g;
            acc = acc*f + part_a[k][tiisg]*g;
            m   = mn;
        }
    }

    if (c >= args.d) {
        return;
    }

    dst[(uint64_t) b*args.d + c] = acc/sum;
}
