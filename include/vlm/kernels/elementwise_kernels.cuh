#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace vlm::kernels {

// y[t, :] = rmsnorm(x[t, :], weight[:], eps)
// x, y: [num_tokens, hidden_size], weight: [hidden_size]
void launch_rmsnorm_fp16(
    const half* x,
    const half* weight,
    half* y,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream = nullptr);

// In-place residual add + RMSNorm:
//   residual[t, :] += x[t, :]
//   y[t, :] = rmsnorm(residual[t, :], weight[:], eps)
void launch_fused_add_rmsnorm_fp16(
    half* residual,
    const half* x,
    const half* weight,
    half* y,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream = nullptr);

// out[i] = silu(gate[i]) * up[i], total_elems = num_tokens * intermediate_size
void launch_swiglu_fp16(
    const half* gate,
    const half* up,
    half* out,
    int64_t total_elems,
    cudaStream_t stream = nullptr);

// Qwen2.5-VL 3D M-RoPE (NeoX half-split style) applied in-place to Q and K:
//   q       : [num_tokens, num_q_heads, head_dim]
//   k       : [num_tokens, num_kv_heads, head_dim]
//   pos_ids : [3, num_tokens] (row 0 = T, row 1 = H, row 2 = W)
//   mrope_section = {sec_t, sec_h, sec_w}, sec_t + sec_h + sec_w == head_dim / 2
void launch_mrope_fp16(
    half* q,
    half* k,
    const int32_t* pos_ids,
    int num_tokens,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float rope_theta,
    int sec_t,
    int sec_h,
    int sec_w,
    cudaStream_t stream = nullptr);

// GPU 端原地 FP32 -> FP16 转换（把 TensorRT ViT 输出直接转成 LLM 输入，零主机拷贝）
void launch_fp32_to_fp16(
    const float* src,
    half* dst,
    int64_t total_elems,
    cudaStream_t stream = nullptr);    
}  // namespace vlm::kernels

