#include "common.h"
#include "dequantize.h"
#include "fa_common.metal"

#define FA_TYPES \
    half,  \
    half,  \
    half,  \
    float, \
    float, \
    float

typedef decltype(kernel_flash_attn_ext<FA_TYPES, half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 64, 64>) flash_attn_ext_t;

template [[host_name("kernel_flash_attn_ext_nvfp4_dk64_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_nvfp4, 4, dequantize_nvfp4, block_nvfp4, 4, dequantize_nvfp4,  64,  64>;
template [[host_name("kernel_flash_attn_ext_nvfp4_dk128_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_nvfp4, 4, dequantize_nvfp4, block_nvfp4, 4, dequantize_nvfp4, 128, 128>;
template [[host_name("kernel_flash_attn_ext_nvfp4_dk192_dv192")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_nvfp4, 4, dequantize_nvfp4, block_nvfp4, 4, dequantize_nvfp4, 192, 192>;
template [[host_name("kernel_flash_attn_ext_nvfp4_dk192_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_nvfp4, 4, dequantize_nvfp4, block_nvfp4, 4, dequantize_nvfp4, 192, 128>;
template [[host_name("kernel_flash_attn_ext_nvfp4_dk256_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_nvfp4, 4, dequantize_nvfp4, block_nvfp4, 4, dequantize_nvfp4, 256, 256>;
template [[host_name("kernel_flash_attn_ext_nvfp4_dk320_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_nvfp4, 4, dequantize_nvfp4, block_nvfp4, 4, dequantize_nvfp4, 320, 256>;
template [[host_name("kernel_flash_attn_ext_nvfp4_dk512_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_nvfp4, 4, dequantize_nvfp4, block_nvfp4, 4, dequantize_nvfp4, 512, 512>;
template [[host_name("kernel_flash_attn_ext_nvfp4_dk576_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_nvfp4, 4, dequantize_nvfp4, block_nvfp4, 4, dequantize_nvfp4, 576, 512>;

#undef FA_TYPES
