#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace vlm::kernels {

// 将新 token 的 K、V 写入 KV Cache 的 [start_pos, start_pos + num_tokens) 位置
//   k_new, v_new     : [num_tokens, num_kv_heads, head_dim]（Decode 时 num_tokens = 1）
//   k_cache, v_cache : [num_kv_heads, max_seq_len, head_dim]
void launch_kv_cache_append_fp16(
    const half* k_new,
    const half* v_new,
    half* k_cache,
    half* v_cache,

    int num_tokens,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    int start_pos,
    cudaStream_t stream = nullptr);

// Decode 阶段单 token GQA 注意力（Online Softmax，零 Shared Memory）
//   q                : [num_q_heads, head_dim]
//   k_cache, v_cache : [num_kv_heads, max_seq_len, head_dim]
//   out              : [num_q_heads, head_dim]
//   seq_len          : 当前有效上下文总长度（含刚刚写入的新 token）
void launch_gqa_decode_attention_fp16(
    const half* q,
    const half* k_cache,
    const half* v_cache,
    half* output,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    int seq_len,
    cudaStream_t stream = nullptr);

// Prefill 阶段批量 Causal GQA 注意力（Online Softmax，2D Grid = [num_q_heads, num_tokens]）
//   q   : [num_tokens, num_q_heads, head_dim]
//   out : [num_tokens, num_q_heads, head_dim]
//   每个 token tok 仅关注历史 [0 .. start_pos + tok]（严格因果掩码）
void launch_gqa_prefill_attention_fp16(
    const half* q,
    const half* k_cache,
    const half* v_cache,
    half* out,
    int num_tokens,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    int start_pos,
    cudaStream_t stream = nullptr);

// CUDA Graph 专用间接版本：从 GPU 显存 *d_cur_pos 读取写入位置（捕获一次、全程复用）
void launch_kv_cache_append_indirect_fp16(
    const half* k_new,
    const half* v_new,
    half* k_cache,
    half* v_cache,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    const int32_t* d_cur_pos,
    cudaStream_t stream = nullptr);

// CUDA Graph 专用间接版本：从 GPU 显存 (*d_cur_pos + 1) 读取有效上下文长度
void launch_gqa_decode_attention_indirect_fp16(
    const half* q,
    const half* k_cache,
    const half* v_cache,
    half* out,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    const int32_t* d_cur_pos,
    cudaStream_t stream = nullptr);

}  // namespace vlm::kernels