#include "common.h"
#include "dequantize.h"
#include "fa_vec_common.metal"

#define FA_TYPES \
    half, \
    half, \
    half, \
    float, \
    float, \
    float

typedef decltype(kernel_flash_attn_ext_vec<FA_TYPES, half4, 1, dequantize_f16_t4, half4, 1, dequantize_f16_t4, 128, 128, 4>) flash_attn_ext_vec_t;

template [[host_name("kernel_flash_attn_ext_vec_nvfp4_dk64_dv64")]]    kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_nvfp4, 16, dequantize_nvfp4_t4, block_nvfp4, 16, dequantize_nvfp4_t4,  64,  64, 2>;
template [[host_name("kernel_flash_attn_ext_vec_nvfp4_dk128_dv128")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_nvfp4, 16, dequantize_nvfp4_t4, block_nvfp4, 16, dequantize_nvfp4_t4, 128, 128, 1>;
template [[host_name("kernel_flash_attn_ext_vec_nvfp4_dk192_dv192")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_nvfp4, 16, dequantize_nvfp4_t4, block_nvfp4, 16, dequantize_nvfp4_t4, 192, 192, 2>;
template [[host_name("kernel_flash_attn_ext_vec_nvfp4_dk192_dv128")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_nvfp4, 16, dequantize_nvfp4_t4, block_nvfp4, 16, dequantize_nvfp4_t4, 192, 128, 2>;
template [[host_name("kernel_flash_attn_ext_vec_nvfp4_dk256_dv256")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_nvfp4, 16, dequantize_nvfp4_t4, block_nvfp4, 16, dequantize_nvfp4_t4, 256, 256, 1>;
template [[host_name("kernel_flash_attn_ext_vec_nvfp4_dk320_dv256")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_nvfp4, 16, dequantize_nvfp4_t4, block_nvfp4, 16, dequantize_nvfp4_t4, 320, 256, 2>;
template [[host_name("kernel_flash_attn_ext_vec_nvfp4_dk512_dv512")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_nvfp4, 16, dequantize_nvfp4_t4, block_nvfp4, 16, dequantize_nvfp4_t4, 512, 512, 1>;
template [[host_name("kernel_flash_attn_ext_vec_nvfp4_dk576_dv512")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_nvfp4, 16, dequantize_nvfp4_t4, block_nvfp4, 16, dequantize_nvfp4_t4, 576, 512, 2>;
#undef FA_TYPES
