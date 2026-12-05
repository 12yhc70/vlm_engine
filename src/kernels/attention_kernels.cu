#include "vlm/kernels/attention_kernels.cuh"
#include "vlm/core/cuda_utils.hpp"

#include <cmath>
#include <stdexcept>

namespace vlm::kernels {

namespace {

// Warp 内 32 线程求总和（汇总到 lane 0）
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

// 1. 将新 token 的 K、V 写入 KV Cache 的 [start_pos, start_pos + num_tokens) 位置
//    输入排布 : [num_tokens, num_kv_heads, head_dim]
//    缓存排布 : [num_kv_heads, max_seq_len, head_dim]
__global__ void kv_cache_append_kernel(
    const half* __restrict__ k_new,
    const half* __restrict__ v_new,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    int num_tokens,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    int start_pos) {
    const int64_t total = static_cast<int64_t>(num_tokens) * num_kv_heads * head_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    // 从一维下标拆解出 (t, kv_h, d) 三维坐标
    const int d    = static_cast<int>(idx % head_dim);
    const int tmp  = static_cast<int>(idx / head_dim);
    const int kv_h = tmp % num_kv_heads;
    const int t    = tmp / num_kv_heads;

    // 写入目标位置：[kv_h, start_pos + t, d]
    const int64_t dst = (static_cast<int64_t>(kv_h) * max_seq_len + (start_pos + t)) * head_dim + d;
    k_cache[dst] = k_new[idx];
    v_cache[dst] = v_new[idx];
}

// 2. Decode 阶段单 token GQA 注意力（Online Softmax，零 Shared Memory）
//    1 个 Block（1 个 Warp = 32 线程）负责计算 1 个 Q Head
//    前提：head_dim == 128（每线程负责 4 个维度：lane, lane+32, lane+64, lane+96）
__global__ void gqa_decode_attention_kernel(
    const half* __restrict__ q,        // [num_q_heads, 128]
    const half* __restrict__ k_cache,  // [num_kv_heads, max_seq_len, 128]
    const half* __restrict__ v_cache,  // [num_kv_heads, max_seq_len, 128]
    half* __restrict__ out,            // [num_q_heads, 128]
    int num_q_heads,
    int num_kv_heads,
    int max_seq_len,
    int seq_len,                       // 当前有效上下文长度（含当前新 token）
    float scale) {                     // 1.0f / sqrtf(128.0f)
    const int q_head = blockIdx.x;                    // 当前 Block 负责的 Q 头 (0..15)
    const int lane   = threadIdx.x;                   // Warp 内线程编号 (0..31)
    const int gqa_ratio = num_q_heads / num_kv_heads; // Qwen2.5-VL-3B: 16 / 2 = 8
    const int kv_head = q_head / gqa_ratio;           // 对应的 KV 头 (0 或 1)

    // 把当前线程负责的 4 个 Q 维度提前常驻到寄存器（全局显存只读 1 次）
    const half* q_ptr = q + q_head * 128;
    float q_reg[4];
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_reg[i] = __half2float(q_ptr[lane + i * 32]);
    }

    // 定位当前 kv_head 在 k_cache 和 v_cache 中的起始指针
    const int64_t kv_head_offset = static_cast<int64_t>(kv_head) * max_seq_len * 128;
    const half* k_head = k_cache + kv_head_offset;
    const half* v_head = v_cache + kv_head_offset;

    //float m = -INFINITY; // Online Softmax 历史最大值
    float m = -1e30f; // Online Softmax 历史最大值
    float l = 0.0f;      // Online Softmax 指数分母和

    // 单遍扫描所有历史位置 t = 0 .. seq_len - 1
    for (int t = 0; t < seq_len; ++t) {
        const half* kt = k_head + static_cast<int64_t>(t) * 128;
        const half* vt = v_head + static_cast<int64_t>(t) * 128;
        

        // 计算当前线程负责的 4 个维度的 Q * K 局部点积
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot += q_reg[i] * __half2float(kt[lane + i * 32]);
        }

        // 全 Warp 规约求和并乘缩放系数，再从 lane 0 广播给全 Warp 32 线程
        float score = warp_reduce_sum(dot) * scale;
        score = __shfl_sync(0xFFFFFFFFu, score, 0);

        // Online Softmax：更新最大值、修正系数、当前权重和分母和
        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float p     = expf(score - m_new);
        l = l * alpha + p;

        // 按 alpha 缩放旧输出累加值，并加上当前权重 * V
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v_val = __half2float(vt[lane + i * 32]);
            o_reg[i] = o_reg[i] * alpha + p * v_val;
        }
        m = m_new;
    }

    // 循环外算一次倒数，归一化并写回全局显存
    const float inv_l = 1.0f / l;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[q_head * 128 + lane + i * 32] = __float2half(o_reg[i] * inv_l);
    }
}

// 3. Prefill 阶段批量 Causal GQA 注意力（Online Softmax）
//    2D Grid: blockIdx.x = q_head (0..15), blockIdx.y = tok (0..num_tokens-1)
__global__ void gqa_prefill_attention_kernel(
    const half* __restrict__ q,        // [num_tokens, num_q_heads, 128]
    const half* __restrict__ k_cache,  // [num_kv_heads, max_seq_len, 128]
    const half* __restrict__ v_cache,  // [num_kv_heads, max_seq_len, 128]
    half* __restrict__ out,            // [num_tokens, num_q_heads, 128]
    int num_q_heads,
    int num_kv_heads,
    int max_seq_len,
    int start_pos,
    float scale) {
    const int q_head = blockIdx.x;
    const int tok    = blockIdx.y;
    const int lane   = threadIdx.x;
    const int causal_len = start_pos + tok + 1;
    const int kv_head = q_head / (num_q_heads / num_kv_heads);

    const int64_t q_off = (static_cast<int64_t>(tok) * num_q_heads + q_head) * 128;
    const half* q_ptr = q + q_off;

    float q_reg[4];
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_reg[i] = __half2float(q_ptr[lane + i * 32]);
    }

    const int64_t kv_head_offset = static_cast<int64_t>(kv_head) * max_seq_len * 128;
    const half* k_head = k_cache + kv_head_offset;
    const half* v_head = v_cache + kv_head_offset;

    float m = -1e30f;
    float l = 0.0f;

    for (int t = 0; t < causal_len; ++t) {
        const half* kt = k_head + static_cast<int64_t>(t) * 128;
        const half* vt = v_head + static_cast<int64_t>(t) * 128;

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot += q_reg[i] * __half2float(kt[lane + i * 32]);
        }
        float score = warp_reduce_sum(dot) * scale;
        score = __shfl_sync(0xFFFFFFFFu, score, 0);

        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float p     = expf(score - m_new);
        l = l * alpha + p;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            o_reg[i] = o_reg[i] * alpha + p * __half2float(vt[lane + i * 32]);
        }
        m = m_new;
    }

    const float inv_l = 1.0f / l;
    half* out_ptr = out + q_off;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out_ptr[lane + i * 32] = __float2half(o_reg[i] * inv_l);
    }
}

// 4. CUDA Graph 专用间接版本（单 token）：从 GPU 显存 *d_cur_pos 读取写入位置
__global__ void kv_cache_append_indirect_kernel(
    const half* __restrict__ k_new,
    const half* __restrict__ v_new,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    const int32_t* __restrict__ d_cur_pos) {
    const int total = num_kv_heads * head_dim;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int cur_pos = d_cur_pos[0];
    const int kv_h = idx / head_dim;
    const int d    = idx - kv_h * head_dim;
    const int64_t dst = (static_cast<int64_t>(kv_h) * max_seq_len + cur_pos) * head_dim + d;
    k_cache[dst] = k_new[idx];
    v_cache[dst] = v_new[idx];
}

// 5. CUDA Graph 专用间接版本：从 GPU 显存 (*d_cur_pos + 1) 读取 seq_len
__global__ void gqa_decode_attention_indirect_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    half* __restrict__ out,
    int num_q_heads,
    int num_kv_heads,
    int max_seq_len,
    const int32_t* __restrict__ d_cur_pos,
    float scale) {
    const int q_head = blockIdx.x;
    const int lane   = threadIdx.x;
    const int kv_head = q_head / (num_q_heads / num_kv_heads);
    const int seq_len = d_cur_pos[0] + 1;

    const half* q_ptr = q + q_head * 128;
    float q_reg[4];
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_reg[i] = __half2float(q_ptr[lane + i * 32]);
    }

    const int64_t kv_head_offset = static_cast<int64_t>(kv_head) * max_seq_len * 128;
    const half* k_head = k_cache + kv_head_offset;
    const half* v_head = v_cache + kv_head_offset;

    float m = -1e30f;
    float l = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        const half* kt = k_head + static_cast<int64_t>(t) * 128;
        const half* vt = v_head + static_cast<int64_t>(t) * 128;

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot += q_reg[i] * __half2float(kt[lane + i * 32]);
        }
        float score = warp_reduce_sum(dot) * scale;
        score = __shfl_sync(0xFFFFFFFFu, score, 0);

        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float p     = expf(score - m_new);
        l = l * alpha + p;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            o_reg[i] = o_reg[i] * alpha + p * __half2float(vt[lane + i * 32]);
        }
        m = m_new;
    }

    const float inv_l = 1.0f / l;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[q_head * 128 + lane + i * 32] = __float2half(o_reg[i] * inv_l);
    }
}

}  // 匿名命名空间结束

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
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    if (start_pos < 0 || start_pos + num_tokens > max_seq_len) {
        throw std::out_of_range("KV Cache 写入位置超出 max_seq_len");
    }
    const int64_t total = static_cast<int64_t>(num_tokens) * num_kv_heads * head_dim;
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    kv_cache_append_kernel<<<blocks, kThreads, 0, stream>>>(
        k_new, v_new, k_cache, v_cache, num_tokens, num_kv_heads, head_dim, max_seq_len, start_pos);
    CUDA_CHECK(cudaGetLastError());
}

void launch_gqa_decode_attention_fp16(
    const half* q,
    const half* k_cache,
    const half* v_cache,
    half* out,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    int seq_len,
    cudaStream_t stream) {
    if (head_dim != 128) {
        throw std::invalid_argument("当前 GQA Decode Attention 仅支持 head_dim == 128");
    }
    if (seq_len <= 0 || seq_len > max_seq_len) {
        throw std::out_of_range("seq_len 超出有效范围");
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    // 1 个 Block（1 个 Warp = 32 线程）负责 1 个 Q Head
    gqa_decode_attention_kernel<<<num_q_heads, 32, 0, stream>>>(
        q, k_cache, v_cache, out, num_q_heads, num_kv_heads, max_seq_len, seq_len, scale);
    CUDA_CHECK(cudaGetLastError());
}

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
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    if (head_dim != 128) {
        throw std::invalid_argument("当前 GQA Prefill Attention 仅支持 head_dim == 128");
    }
    if (start_pos < 0 || start_pos + num_tokens > max_seq_len) {
        throw std::out_of_range("Prefill seq_len 超出 max_seq_len");
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(num_tokens));
    gqa_prefill_attention_kernel<<<grid, 32, 0, stream>>>(
        q, k_cache, v_cache, out, num_q_heads, num_kv_heads, max_seq_len, start_pos, scale);
    CUDA_CHECK(cudaGetLastError());
}

void launch_kv_cache_append_indirect_fp16(
    const half* k_new,
    const half* v_new,
    half* k_cache,
    half* v_cache,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    const int32_t* d_cur_pos,
    cudaStream_t stream) {
    const int total = num_kv_heads * head_dim;
    constexpr int kThreads = 256;
    const int blocks = (total + kThreads - 1) / kThreads;
    kv_cache_append_indirect_kernel<<<blocks, kThreads, 0, stream>>>(
        k_new, v_new, k_cache, v_cache, num_kv_heads, head_dim, max_seq_len, d_cur_pos);
    CUDA_CHECK(cudaGetLastError());
}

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
    cudaStream_t stream) {
    if (head_dim != 128) {
        throw std::invalid_argument("当前 GQA Decode Attention 仅支持 head_dim == 128");
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    gqa_decode_attention_indirect_kernel<<<num_q_heads, 32, 0, stream>>>(
        q, k_cache, v_cache, out, num_q_heads, num_kv_heads, max_seq_len, d_cur_pos, scale);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace vlm::kernels