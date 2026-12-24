#pragma once

#include "common.h"

void quantize_q1_0(device const float * src, device block_q1_0 & dst) {
    float sum_abs = 0.0f;
    for (int j = 0; j < QK1_0; j++) {
        sum_abs += fabs(src[j]);
    }
    dst.d = sum_abs / QK1_0;

    for (int j = 0; j < QK1_0 / 8; j++) {
        dst.qs[j] = 0;
    }
    for (int j = 0; j < QK1_0; j++) {
        if (src[j] >= 0.0f) {
            dst.qs[j / 8] |= (1 << (j % 8));
        }
    }
}

void quantize_q2_0(device const float * src, device block_q2_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f;
    for (int j = 0; j < QK2_0; j++) {
        float a = fabs(src[j]);
        if (a > amax) amax = a;
    }
    const float d = amax;
    dst.d = d;

    const float id = d > 0.0f ? 1.0f / d : 0.0f;

    for (int j = 0; j < QK2_0 / 4; j++) {
        dst.qs[j] = 0;
    }
    for (int j = 0; j < QK2_0; j++) {
        int q = (int)round(src[j] * id) + 1;
        q = max(0, min(3, q));
        dst.qs[j / 4] |= (q << (2 * (j % 4)));
    }
}

template<typename T>
void quantize_q4_0(device const T * src, device block_q4_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max
    float max  = 0.0f;

    for (int j = 0; j < QK4_0; j++) {
        const float v = (float) src[j];
        if (amax < fabs(v)) {
            amax = fabs(v);
            max  = v;
        }
    }

    const float d = max / -8;
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;

    for (int j = 0; j < QK4_0/2; ++j) {
        const float x0 = (float) src[0       + j]*id;
        const float x1 = (float) src[QK4_0/2 + j]*id;

        const uint8_t xi0 = MIN(15, (int8_t)(x0 + 8.5f));
        const uint8_t xi1 = MIN(15, (int8_t)(x1 + 8.5f));

        dst.qs[j]  = xi0;
        dst.qs[j] |= xi1 << 4;
    }
}

template<typename T>
void quantize_q4_1(device const T * src, device block_q4_1 & dst) {
#pragma METAL fp math_mode(safe)
    float min = FLT_MAX;
    float max = -FLT_MAX;

    for (int j = 0; j < QK4_1; j++) {
        const float v = (float) src[j];
        if (min > v) min = v;
        if (max < v) max = v;
    }

    const float d = (max - min) / ((1 << 4) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;
    dst.m = min;

    for (int j = 0; j < QK4_1/2; ++j) {
        const float x0 = ((float) src[0       + j] - min)*id;
        const float x1 = ((float) src[QK4_1/2 + j] - min)*id;

        const uint8_t xi0 = MIN(15, (int8_t)(x0 + 0.5f));
        const uint8_t xi1 = MIN(15, (int8_t)(x1 + 0.5f));

        dst.qs[j]  = xi0;
        dst.qs[j] |= xi1 << 4;
    }
}

template<typename T>
void quantize_q5_0(device const T * src, device block_q5_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max
    float max  = 0.0f;

    for (int j = 0; j < QK5_0; j++) {
        const float v = (float) src[j];
        if (amax < fabs(v)) {
            amax = fabs(v);
            max  = v;
        }
    }

    const float d = max / -16;
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_0/2; ++j) {
        const float x0 = (float) src[0       + j]*id;
        const float x1 = (float) src[QK5_0/2 + j]*id;

        const uint8_t xi0 = MIN(31, (int8_t)(x0 + 16.5f));
        const uint8_t xi1 = MIN(31, (int8_t)(x1 + 16.5f));

        dst.qs[j] = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
    }

    thread const uint8_t * qh8 = (thread const uint8_t *)&qh;

    for (int j = 0; j < 4; ++j) {
        dst.qh[j] = qh8[j];
    }
}

template<typename T>
void quantize_q5_1(device const T * src, device block_q5_1 & dst) {
#pragma METAL fp math_mode(safe)
    float max = (float) src[0];
    float min = (float) src[0];

    for (int j = 1; j < QK5_1; j++) {
        const float v = (float) src[j];
        min = v < min ? v : min;
        max = v > max ? v : max;
    }

    const float d = (max - min) / 31;
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;
    dst.m = min;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_1/2; ++j) {
        const float x0 = ((float) src[0       + j] - min)*id;
        const float x1 = ((float) src[QK5_1/2 + j] - min)*id;

        const uint8_t xi0 = (uint8_t)(x0 + 0.5f);
        const uint8_t xi1 = (uint8_t)(x1 + 0.5f);

        dst.qs[j] = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_1/2);
    }

    thread const uint8_t * qh8 = (thread const uint8_t *)&qh;

    for (int j = 0; j < 4; ++j) {
        dst.qh[j] = qh8[j];
    }
}

template<typename T>
void quantize_q8_0(device const T * src, device block_q8_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK8_0; j++) {
        const float v = (float) src[j];
        amax = MAX(amax, fabs(v));
    }

    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;

    for (int j = 0; j < QK8_0; ++j) {
        const float x0 = (float) src[j]*id;

        dst.qs[j] = round(x0);
    }
}

template<typename T>
void quantize_iq4_nl(device const T * src, device block_iq4_nl & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max
    float max  = 0.0f;

    for (int j = 0; j < QK4_NL; j++) {
        const float v = (float) src[j];
        if (amax < fabs(v)) {
            amax = fabs(v);
            max  = v;
        }
    }

    const float d = max / kvalues_iq4nl_f[0];
    const float id = d ? 1.0f/d : 0.0f;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK4_NL/2; ++j) {
        const float x0 = (float) src[0        + j]*id;
        const float x1 = (float) src[QK4_NL/2 + j]*id;

        const uint8_t xi0 = best_index_int8(16, kvalues_iq4nl_f, x0);
        const uint8_t xi1 = best_index_int8(16, kvalues_iq4nl_f, x1);

        dst.qs[j] = xi0 | (xi1 << 4);

        const float v0 = kvalues_iq4nl_f[xi0];
        const float v1 = kvalues_iq4nl_f[xi1];
        const float w0 = (float) src[0        + j]*(float) src[0        + j];
        const float w1 = (float) src[QK4_NL/2 + j]*(float) src[QK4_NL/2 + j];
        sumqx += w0*v0*(float) src[j] + w1*v1*(float) src[QK4_NL/2 + j];
        sumq2 += w0*v0*v0 + w1*v1*v1;

    }

    dst.d = sumq2 > 0 ? sumqx/sumq2 : d;
}

void quantize_tq2_0(device const float * src, device block_tq2_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK_K; j++) {
        const float v = src[j];
        amax = MAX(amax, fabs(v));
    }

    const float d = amax;
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = (half) d;

    for (int j = 0; j < QK_K/4; j += 32) {
        for (int m = 0; m < 32; ++m) {
            uint8_t q = 0;
            for (int n = 0; n < 4; ++n) {
                // -1, 0, 1 -> 0, 1, 2
                int xi = (int)round(src[m + n*32] * id) + 1;
                q += (uint8_t)((xi & 3) << (2*n));
            }
            dst.qs[j + m] = q;
        }
        src += 4*32;
    }
}

// NVFP4: 64 values per block, 4 sub-blocks of 16 with one UE4M3 scale byte each.
//
// The grid, the scale encoder and the scale decoder are ports of kvalues_fp4
// (ggml-common.h) and ggml_fp32_to_ue4m3 / ggml_ue4m3_to_fp32 (ggml-impl.h), and the
// candidate search keeps the reference tie rule (ascending scan, first strict minimum
// wins). That is deliberate: the bytes this kernel writes must equal
// quantize_row_nvfp4_ref, which test-quant-fuzz enforces. Any change here has to be
// mirrored there, or the fuzzer will fail.

constexpr constant static float nvfp4_grid[16] = {
    0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
    0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f,
};

static inline float nvfp4_ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7F) {
        return 0.0f;
    }
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;

    float raw;
    if (exp == 0) {
        raw = ldexp((float) man, -9);
    } else {
        raw = ldexp(1.0f + (float) man / 8.0f, exp - 7);
    }
    return raw * 0.5f;
}

static inline uint8_t nvfp4_fp32_to_ue4m3(float x) {
    if (!(x > 0.0f)) {
        return 0;
    }
    if (x > 448.0f) {
        x = 448.0f;
    }

    const uint32_t bits = as_type<uint32_t>(x);

    const int fp32_exp = (int) ((bits >> 23) & 0xFF) - 127;
    const int fp32_man = (int) ((bits >> 20) & 0x7);

    int ue4m3_exp = fp32_exp + 7;

    if (ue4m3_exp <= 0) {
        // subnormal: value = man * 2^-9
        int man = (int) (x*512.0f + 0.5f);
        if (man > 7) {
            man = 7;
        }
        if (man < 1) {
            return 0;
        }
        return (uint8_t) man;
    }
    if (ue4m3_exp >= 15) {
        return 0x7E;
    }

    const int round_bit = (int) ((bits >> 19) & 1);
    int ue4m3_man = fp32_man + round_bit;

    if (ue4m3_man > 7) {
        ue4m3_man = 0;
        ue4m3_exp++;
        if (ue4m3_exp >= 15) {
            return 0x7E;
        }
    }
    return (uint8_t) ((ue4m3_exp << 3) | ue4m3_man);
}

static inline int nvfp4_best_index(float x, float e) {
    int   best_index = 0;
    float best_err   = fabs(nvfp4_grid[0]*e - x);

    for (int i = 1; i < 16; i++) {
        const float err = fabs(nvfp4_grid[i]*e - x);
        if (err < best_err) {           // strict: the first minimum wins, as in the reference
            best_index = i;
            best_err   = err;
        }
    }
    return best_index;
}

void quantize_nvfp4(device const float * src, device block_nvfp4 & dst) {
#pragma METAL fp math_mode(safe)
    for (int s = 0; s < QK_NVFP4/QK_NVFP4_SUB; s++) {
        device const float * xb = src + s*QK_NVFP4_SUB;

        float amax = 0.0f;
        for (int j = 0; j < QK_NVFP4_SUB; j++) {
            amax = MAX(amax, fabs(xb[j]));
        }

        // 6.0 is the largest E2M1 magnitude, so amax/6 maps the sub-block peak onto it
        const uint8_t ue = nvfp4_fp32_to_ue4m3(amax/6.0f);
        dst.d[s] = ue;
        const float d = nvfp4_ue4m3_to_fp32(ue);

        for (int j = 0; j < QK_NVFP4_SUB/2; j++) {
            const int i0 = nvfp4_best_index(xb[j],                    d);
            const int i1 = nvfp4_best_index(xb[j + QK_NVFP4_SUB/2],   d);

            dst.qs[s*(QK_NVFP4_SUB/2) + j] = (uint8_t) (i0 | (i1 << 4));
        }
    }
}
