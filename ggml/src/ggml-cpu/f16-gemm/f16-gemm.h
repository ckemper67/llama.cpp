#pragma once

#include "ggml-backend.h"

// GGML internal header

// CPU extra buffer type that stores matmul weights as f16 (any type with to_float is converted when it is set)
// and runs MUL_MAT through a matrix engine picked for the CPU (e.g. Apple's AMX through Accelerate BNNS).
// Opt-in: only available when GGML_CPU_F16_GEMM is set, since the f16 copy takes more memory than a
// quantized weight and only pays off for large batches (prompt processing).
//   GGML_CPU_F16_GEMM=1       use the first available implementation
//   GGML_CPU_F16_GEMM=<name>  use that implementation (see ggml_cpu_f16_gemm_impls in f16-gemm.cpp)
// returns nullptr when not enabled or no implementation is available
ggml_backend_buffer_type_t ggml_backend_cpu_f16_gemm_buffer_type(void);
