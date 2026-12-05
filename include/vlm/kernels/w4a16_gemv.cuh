#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace vlm::kernels {

// y[N] = W_w4a16[N, K] * x[K] + bias[N] (optional)
//   x       : [K] FP16
//   qweight : [N, K / 8] uint32_t (8 nibbles/word, +8 offset)
//   scales  : [N, K / group_size] FP16
//   bias    : [N] FP16 or nullptr
//   y       : [N] FP16
void launch_w4a16_gemv_fp16(
    const half* x,
    const uint32_t* qweight,
    const half* scales,
    const half* bias,
    half* y,
    int N,
    int K,
    int group_size,
    cudaStream_t stream = nullptr);

// Prefill 专用：将 W4A16 权重 [N, K/8] + scales [N, K/G] 反量化到共享 FP16 缓冲 [N, K]
// 配合 cuBLAS Tensor Core GEMM 使用，每层权重仅读取 1 次
void launch_dequant_w4_to_fp16(
    const uint32_t* qweight,
    const half* scales,
    half* out_fp16,
    int N,
    int K,
    int group_size,
    cudaStream_t stream = nullptr);

// 给批量矩阵 y[num_tokens, N] 的每一行原地加上 bias[N]
void launch_add_bias_fp16(
    half* y,
    const half* bias,
    int num_tokens,
    int N,
    cudaStream_t stream = nullptr);

}  // namespace vlm::kernels