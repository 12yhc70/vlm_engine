#include "vlm/kernels/lm_head_kernels.cuh"
#include "vlm/core/cuda_utils.hpp"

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

// 1. 词表查表：每个 Block 负责 1 个 token，用 uint4（8 个 half）向量化拷贝整行
__global__ void embedding_lookup_fp16_kernel(
    const int32_t* __restrict__ token_ids,
    const half* __restrict__ embed_table,
    half* __restrict__ out,
    int hidden_size) {
    const int tok = blockIdx.x;
    const int tid = token_ids[tok];
    const int vec8_cols = hidden_size >> 3;  // hidden_size / 8

    const uint4* src = reinterpret_cast<const uint4*>(
        embed_table + static_cast<int64_t>(tid) * hidden_size);
    uint4* dst = reinterpret_cast<uint4*>(
        out + static_cast<int64_t>(tok) * hidden_size);

    for (int i = threadIdx.x; i < vec8_cols; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// 2. FP16 GEMV（专供 lm_head [151936, 2048]）：1 个 Warp 负责 1 行输出
__global__ void fp16_gemv_to_fp32_kernel(
    const half* __restrict__ x,       // [K]
    const half* __restrict__ weight,  // [N, K]
    float* __restrict__ logits,       // [N]
    int N,
    int K) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp_in_block;
    if (row >= N) return;

    const int k_vec8 = K >> 3;  // 每行有多少个 uint4（每 1 个 uint4 = 8 个 half）
    const uint4* w_vec8 = reinterpret_cast<const uint4*>(
        weight + static_cast<int64_t>(row) * K);
    const uint4* x_vec8 = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    // 32 线程跨步 32 合并读取 uint4（每拍读 512 字节 = 4 条完整缓存行）
    for (int v = lane; v < k_vec8; v += 32) {
        const uint4 wv = w_vec8[v];
        const uint4 xv = x_vec8[v];
        const half2* wh = reinterpret_cast<const half2*>(&wv);// 4 个 half2（8 个 half）
        const half2* xh = reinterpret_cast<const half2*>(&xv);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __half22float2(wh[j]);
            const float2 xf = __half22float2(xh[j]);
            acc += wf.x * xf.x + wf.y * xf.y;
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        logits[row] = acc;
    }
}

// 3. GPU 端 Argmax：单 Block 256 线程扫完整个词表，两级规约找出最大值下标
__global__ void argmax_fp32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_token_id,
    int N) {
    __shared__ float smem_val[8];   // 256 线程 = 8 个 Warp
    __shared__ int32_t smem_idx[8];

    float best_val = -1e30f;
    int32_t best_idx = 0;

    // 跨步扫描全部 N 个 logits
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = logits[i];
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }

    // 第一级：Warp 内规约（同步交换值和下标）
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_val = __shfl_down_sync(0xFFFFFFFFu, best_val, offset);
        const int32_t other_idx = __shfl_down_sync(0xFFFFFFFFu, best_idx, offset);
        if (other_val > best_val) {
            best_val = other_val;
            best_idx = other_idx;
        }
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem_val[warp] = best_val;
        smem_idx[warp] = best_idx;
    }
    __syncthreads();

    // 第二级：Warp 0 汇总 8 个 Warp 的冠军
    if (warp == 0) {
        best_val = (lane < 8) ? smem_val[lane] : -1e30f;
        best_idx = (lane < 8) ? smem_idx[lane] : 0;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            const float other_val = __shfl_down_sync(0xFFFFFFFFu, best_val, offset);
            const int32_t other_idx = __shfl_down_sync(0xFFFFFFFFu, best_idx, offset);
            if (other_val > best_val) {
                best_val = other_val;
                best_idx = other_idx;
            }
        }
        if (lane == 0) {
            out_token_id[0] = best_idx;
        }
    }
}

}  // 匿名命名空间结束

void launch_embedding_lookup_fp16(
    const int32_t* token_ids,
    const half* embed_table,
    half* out,
    int num_tokens,
    int hidden_size,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    if ((hidden_size % 8) != 0) {
        throw std::invalid_argument("launch_embedding_lookup_fp16: hidden_size 必须能被 8 整除");
    }
    embedding_lookup_fp16_kernel<<<num_tokens, 256, 0, stream>>>(
        token_ids, embed_table, out, hidden_size);
    CUDA_CHECK(cudaGetLastError());
}

void launch_fp16_gemv_to_fp32(
    const half* x,
    const half* weight,
    float* logits,
    int N,
    int K,
    cudaStream_t stream) {
    if ((K % 8) != 0) {
        throw std::invalid_argument("launch_fp16_gemv_to_fp32: K 必须能被 8 整除");
    }
    constexpr int kWarpsPerBlock = 4;
    constexpr int kThreads = kWarpsPerBlock * 32;  // 128
    const int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    fp16_gemv_to_fp32_kernel<<<blocks, kThreads, 0, stream>>>(x, weight, logits, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void launch_argmax_fp32(
    const float* logits,
    int32_t* out_token_id,
    int N,
    cudaStream_t stream) {
    if (N <= 0) return;
    argmax_fp32_kernel<<<1, 256, 0, stream>>>(logits, out_token_id, N);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace vlm::kernels