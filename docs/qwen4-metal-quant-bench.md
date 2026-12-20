# Qwen4-35B-A3B Metal Quantization Benchmark Report (M1 Ultra)

## Hardware and Setup

- Device: Apple M1 Ultra (128 GB unified memory, 118111.60 MB recommendedMaxWorkingSetSize, 112640 MB Metal device memory)
- Metal capabilities: `MTLGPUFamilyApple7`, `has tensor = false` (no hardware FP8 tensor instructions)
- Branch: `feat/qwen-metal` (`llama.cpp-qwen`)
- Binary: `build/bin/test-backend-ops`

## Proxy Benchmark Suite

The `qwen4-35b-a3b` block in `tests/test-backend-ops.cpp` (`make_test_cases_perf()`) covers 12 types (`F16`, `BF16`, `F8_E4M3`, `MXFP8`, `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q4_0`, `IQ4_XS`, `MXFP4`, `NVFP4`) at Qwen4-35B-A3B exact shapes:

- Routed MoE (`MUL_MAT_ID`, `n_mats=256`, `n_used=8`):
  - Unfused gate/up: `m=512, k=2048, b=false` for `bs` in `{1, 8, 32, 64, 128, 256, 512}`
  - Down projection: `m=2048, k=512, b=true` for `bs` in `{1, 8, 32, 64, 128, 256, 512}`
  - Fused gate+up: `m=1024, k=2048, b=false` for `bs` in `{1, 512}`
- Dense GDN/QSA projections (`MUL_MAT`):
  - `{12288, 2048}` (`wqkv_z`), `{8192, 2048}` (`wqkv`/`wq`), `{2048, 4096}` (`ssm_out`/`wo`) at `bs` in `{1, 512}`
  - Cold-cache dense decode: `{12288, 2048}` at `n=1`, `bs={4, 1}` (4 independent weight matrices to exceed SLC)
- Output head (`MUL_MAT`):
  - `{248320, 2048}` at `n=1`

Note: A single `MUL_MAT_ID` active set (`n=1`, `8` experts) fits inside M1 Ultra's SLC, so repeated `n=1` iterations reflect cache-hit speeds rather than cold DRAM streaming across 40 layers. The `bs=[4,1]` dense decode case and `{248320, 2048}` output head reflect DRAM-bound decode.

### Reproduce

```sh
# MoE routed experts
./build/bin/test-backend-ops perf -b MTL0 -o MUL_MAT_ID -p 'n_mats=256,n_used=8,b=[01],m=(512|1024|2048),n=(1|512),k=(2048|512),'

# Dense projections + cold-cache decode + output head
./build/bin/test-backend-ops perf -b MTL0 -o MUL_MAT -p 'type_b=f32,m=(12288|248320),n=(1|512),k=2048,'
```

## Measured Results (`MTL0`)

### MoE Routed Experts (`n_mats=256, n_used=8`)

| Quant | Gate+Up Fused `n=1` (`1024x2048`) | Down `n=1` (`2048x512`) | Gate+Up Fused `n=512` (`1024x2048`) | Down `n=512` (`2048x512`) |
| :--- | ---: | ---: | ---: | ---: |
| `Q4_0` | 18.03 us (1.86 TFLOPS) | 80.03 us (209.65 GFLOPS) | 2070.56 us (8.30 TFLOPS) | 1636.80 us (5.25 TFLOPS) |
| `Q8_0` | 23.39 us (1.43 TFLOPS) | 64.48 us (260.21 GFLOPS) | 2129.20 us (8.07 TFLOPS) | 1581.53 us (5.43 TFLOPS) |
| `Q4_K` | 23.43 us (1.43 TFLOPS) | 121.23 us (138.39 GFLOPS) | 2382.91 us (7.21 TFLOPS) | 1958.56 us (4.39 TFLOPS) |
| `NVFP4` | 26.27 us (1.28 TFLOPS) | 62.78 us (267.24 GFLOPS) | 2214.06 us (7.76 TFLOPS) | 1391.68 us (6.17 TFLOPS) |
| `IQ4_XS` | 26.58 us (1.26 TFLOPS) | 71.72 us (233.93 GFLOPS) | 2315.82 us (7.42 TFLOPS) | 1421.76 us (6.04 TFLOPS) |
| `Q5_K` | 27.15 us (1.24 TFLOPS) | 133.97 us (125.23 GFLOPS) | 2717.77 us (6.32 TFLOPS) | 2040.09 us (4.21 TFLOPS) |
| `MXFP4` | 28.43 us (1.18 TFLOPS) | 68.84 us (243.71 GFLOPS) | 2107.94 us (8.15 TFLOPS) | 1291.72 us (6.65 TFLOPS) |
| `Q6_K` | 29.27 us (1.15 TFLOPS) | 62.87 us (266.84 GFLOPS) | 2772.69 us (6.20 TFLOPS) | 1578.75 us (5.44 TFLOPS) |
| `MXFP8` | 30.39 us (1.10 TFLOPS) | 66.94 us (250.63 GFLOPS) | 2567.40 us (6.69 TFLOPS) | 1414.87 us (6.07 TFLOPS) |
| `F16` | 35.45 us (946.61 GFLOPS) | 74.88 us (224.05 GFLOPS) | 2300.83 us (7.47 TFLOPS) | 1759.63 us (4.88 TFLOPS) |
| `F8_E4M3` | 39.50 us (849.49 GFLOPS) | 106.09 us (158.14 GFLOPS) | 2312.66 us (7.43 TFLOPS) | 2052.28 us (4.19 TFLOPS) |
| `BF16` | 35.45 us (946.61 GFLOPS) | 82.58 us (203.16 GFLOPS) | 3989.81 us (4.31 TFLOPS) | 1793.92 us (4.79 TFLOPS) |

Note: At unfused `m=512, n=1, k=2048`, `BF16` measured 43.61 us (384.70 GFLOPS), `MXFP8` 31.68 us (529.66 GFLOPS), `NVFP4` 34.20 us (490.51 GFLOPS), `Q8_0` 34.55 us (485.57 GFLOPS), `F8_E4M3` 35.11 us (477.79 GFLOPS), and `F16` 40.14 us (417.92 GFLOPS).

### Dense Projections and Output Head (`MUL_MAT`)

| Quant | Cold `12288x2048` `n=1` (`bs=[4,1]`) | Output `248320x2048` `n=1` | Prefill `12288x2048` `n=512` |
| :--- | ---: | ---: | ---: |
| `Q4_0` | 85.56 us (2.35 TFLOPS) | 506.39 us (2.01 TFLOPS) | 2761.68 us (9.33 TFLOPS) |
| `IQ4_XS` | 101.31 us (1.99 TFLOPS) | 481.27 us (2.11 TFLOPS) | 2359.64 us (10.92 TFLOPS) |
| `Q4_K` | 128.73 us (1.56 TFLOPS) | 601.10 us (1.69 TFLOPS) | 2360.08 us (10.92 TFLOPS) |
| `Q6_K` | 149.86 us (1.34 TFLOPS) | 1138.43 us (893.44 GFLOPS) | 4362.54 us (5.91 TFLOPS) |
| `NVFP4` | 156.85 us (1.28 TFLOPS) | 533.52 us (1.91 TFLOPS) | 2453.73 us (10.50 TFLOPS) |
| `Q5_K` | 166.35 us (1.21 TFLOPS) | 866.91 us (1.17 TFLOPS) | 3039.99 us (8.48 TFLOPS) |
| `MXFP4` | 190.84 us (1.05 TFLOPS) | 867.70 us (1.17 TFLOPS) | 2392.82 us (10.77 TFLOPS) |
| `Q8_0` | 191.36 us (1.05 TFLOPS) | 1008.98 us (1.01 TFLOPS) | 2357.54 us (10.93 TFLOPS) |
| `MXFP8` | 229.40 us (877.62 GFLOPS) | 960.32 us (1.06 TFLOPS) | 2786.55 us (9.25 TFLOPS) |
| `F8_E4M3` | 336.58 us (598.15 GFLOPS) | 1581.12 us (643.29 GFLOPS) | 4311.94 us (5.98 TFLOPS) |
| `BF16` | 407.65 us (493.87 GFLOPS) | 1923.06 us (528.91 GFLOPS) | 2226.44 us (11.57 TFLOPS) |
| `F16` | 507.74 us (396.51 GFLOPS) | 2838.89 us (358.28 GFLOPS) | 2488.47 us (10.36 TFLOPS) |

## Official `Qwen/Qwen4-35B-A3B-FP8` Checkpoint Notes

- **Quality and format:** `Qwen/Qwen4-35B-A3B-FP8` uses `[128, 128]` block-wise `E4M3` scaling while keeping sensitive modules (embeddings, `lm_head`, vision tower, linear-attention projections, routers, shared experts) in `BF16`. Quality is near-lossless vs `BF16`, avoiding the long-horizon reasoning degradation seen in aggressive 3-bit and uniform 4-bit quants.
- **Conversion in `llama.cpp`:** Native `GGML_TYPE_F8_E4M3` only supports per-tensor or per-output-channel scales (`conversion/base.py`), so `[128, 128]` block-scaled weights must be dequantized during conversion (for example with `--fp8-as-q8`). The PLE n-gram table uses a single scalar scale (`ngram_embedding.weight_scale`) and is preserved as `F8_E4M3` (`conversion/qwen4exp.py`).
- **M1 Ultra (`F8_E4M3` vs `Q8_0`):** Because M1 Ultra lacks hardware FP8 instructions, Metal dequantizes `F8_E4M3` through a 256-entry threadgroup LUT. `Q8_0` beats `F8_E4M3` across every measured kernel on M1 Ultra (about 1.6x-1.8x faster on cold dense decode, output head, MoE down-proj, and dense prefill) at a comparable ~60 GB footprint.

## Recommendations for M1 Ultra (128 GB)

- **Default quality + speed:** `Q8_0` (either converted from `Qwen4-35B-A3B-FP8` via `--fp8-as-q8` or quantized from `BF16`).
- **Lower bandwidth / faster decode:** Mixed `Q8_0` for trunk, attention, and shared experts with `Q6_K`, `NVFP4`, or `IQ4_XS` for routed MoE experts.
