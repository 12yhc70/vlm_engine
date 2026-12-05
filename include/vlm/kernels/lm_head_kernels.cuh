#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace vlm::kernels {

// 词表查表：out[t, :] = embed_table[token_ids[t], :]
//   token_ids   : [num_tokens] (int32，GPU 显存)
//   embed_table : [vocab_size, hidden_size] (FP16)
//   out         : [num_tokens, hidden_size] (FP16)
void launch_embedding_lookup_fp16(
    const int32_t* token_ids,
    const half* embed_table,
    half* out,
    int num_tokens,
    int hidden_size,
    cudaStream_t stream = nullptr);

// FP16 线性层 GEMV（专供 lm_head）：logits[n] = dot(weight[n, :], x[:])
//   x      : [K] (FP16)
//   weight : [N, K] (FP16，如 [151936, 2048])
//   logits : [N] (FP32)
void launch_fp16_gemv_to_fp32(
    const half* x,
    const half* weight,
    float* logits,
    int N,
    int K,
    cudaStream_t stream = nullptr);

// GPU 端 Argmax：找出 logits[0..N-1] 中最大值的下标写入 out_token_id[0]
void launch_argmax_fp32(
    const float* logits,
    int32_t* out_token_id,
    int N,
    cudaStream_t stream = nullptr);

}  // namespace vlm::kernels