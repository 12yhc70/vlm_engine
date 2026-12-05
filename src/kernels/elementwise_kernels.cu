#include "vlm/kernels/elementwise_kernels.cuh"
#include "vlm/core/cuda_utils.hpp"

#include <cmath>

namespace vlm::kernels {

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();

    float total = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
    if (warp == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) {
            smem[0] = total;
        }
    }
    __syncthreads();
    return smem[0];
}

// Vectorized 8x FP16 (128-bit) RMSNorm kernel (for hidden_size % 8 == 0)
template <bool kFusedResidual>
__global__ void rmsnorm_fp16_vec8_kernel(
    half* __restrict__ residual,   // used only when kFusedResidual == true
    const half* __restrict__ x,
    const half* __restrict__ weight,
    half* __restrict__ y,
    int hidden_size,
    float eps) {
    const int row = blockIdx.x;
    const int vec_cols = hidden_size >> 3;  // hidden_size / 8

    const uint4* x_vec = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * hidden_size);
    const uint4* w_vec = reinterpret_cast<const uint4*>(weight);
    uint4* y_vec = reinterpret_cast<uint4*>(y + static_cast<int64_t>(row) * hidden_size);
    uint4* res_vec = kFusedResidual
        ? reinterpret_cast<uint4*>(residual + static_cast<int64_t>(row) * hidden_size)
        : nullptr;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < vec_cols; i += blockDim.x) {
        uint4 xv = x_vec[i];
        half2* xh = reinterpret_cast<half2*>(&xv);

        if constexpr (kFusedResidual) {
            uint4 rv = res_vec[i];
            half2* rh = reinterpret_cast<half2*>(&rv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh[j]);
                float2 rf = __half22float2(rh[j]);
                float v0 = rf.x + xf.x;
                float v1 = rf.y + xf.y;
                rh[j] = __floats2half2_rn(v0, v1);
                sum_sq += v0 * v0 + v1 * v1;
            }
            res_vec[i] = rv;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh[j]);
                sum_sq += xf.x * xf.x + xf.y * xf.y;
            }
        }
    }

    const float inv_rms = rsqrtf(block_reduce_sum(sum_sq) / static_cast<float>(hidden_size) + eps);

    for (int i = threadIdx.x; i < vec_cols; i += blockDim.x) {
        uint4 src = kFusedResidual ? res_vec[i] : x_vec[i];
        uint4 wv = w_vec[i];
        uint4 outv;

        const half2* sh = reinterpret_cast<const half2*>(&src);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        half2* oh = reinterpret_cast<half2*>(&outv);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 sf = __half22float2(sh[j]);
            float2 wf = __half22float2(wh[j]);
            oh[j] = __floats2half2_rn(sf.x * inv_rms * wf.x, sf.y * inv_rms * wf.y);
        }
        y_vec[i] = outv;
    }
}

__global__ void swiglu_fp16_vec8_kernel(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half* __restrict__ out,
    int64_t total_vec8) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec8) {
        return;
    }

    uint4 gv = reinterpret_cast<const uint4*>(gate)[idx];
    uint4 uv = reinterpret_cast<const uint4*>(up)[idx];
    uint4 ov;

    const half2* gh = reinterpret_cast<const half2*>(&gv);
    const half2* uh = reinterpret_cast<const half2*>(&uv);
    half2* oh = reinterpret_cast<half2*>(&ov);

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = __half22float2(gh[j]);
        float2 uf = __half22float2(uh[j]);
        float s0 = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
        float s1 = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
        oh[j] = __floats2half2_rn(s0, s1);
    }
    reinterpret_cast<uint4*>(out)[idx] = ov;
}

// 1 block per token; threads iterate over (head, d in [0, head_dim/2))
__global__ void mrope_fp16_kernel(
    half* __restrict__ q,
    half* __restrict__ k,
    const int32_t* __restrict__ pos_ids,
    int num_tokens,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float rope_theta,
    int sec_t,
    int sec_h) {
    const int tok = blockIdx.x;
    const int half_dim = head_dim >> 1;
    const int total_heads = num_q_heads + num_kv_heads;
    const int total_pairs = total_heads * half_dim;

    const int32_t pos_t = pos_ids[tok];
    const int32_t pos_h = pos_ids[num_tokens + tok];
    const int32_t pos_w = pos_ids[2 * num_tokens + tok];

    for (int idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
        const int h = idx / half_dim;
        const int d = idx - h * half_dim;

        // Select 3D position coordinate according to mrope_section = [sec_t, sec_h, sec_w]
        int32_t pos = pos_w;
        if (d < sec_t) {
            pos = pos_t;
        } else if (d < sec_t + sec_h) {
            pos = pos_h;
        }

        const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
        const float angle = static_cast<float>(pos) * inv_freq;
        float sin_v = 0.0f;
        float cos_v = 0.0f;
        sincosf(angle, &sin_v, &cos_v);

        half* base = nullptr;
        if (h < num_q_heads) {
            base = q + (static_cast<int64_t>(tok) * num_q_heads + h) * head_dim;
        } else {
            const int kv_h = h - num_q_heads;
            base = k + (static_cast<int64_t>(tok) * num_kv_heads + kv_h) * head_dim;
        }

        const float x0 = __half2float(base[d]);
        const float x1 = __half2float(base[d + half_dim]);
        base[d] = __float2half(x0 * cos_v - x1 * sin_v);
        base[d + half_dim] = __float2half(x1 * cos_v + x0 * sin_v);
    }
}

__global__ void fp32_to_fp16_kernel(
    const float* __restrict__ src,
    half* __restrict__ dst,
    int64_t total_elems) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        dst[idx] = __float2half(src[idx]);
    }
}
}  // namespace

void launch_rmsnorm_fp16(
    const half* x,
    const half* weight,
    half* y,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    if ((hidden_size % 8) != 0) {
        throw std::invalid_argument("launch_rmsnorm_fp16 requires hidden_size % 8 == 0");
    }
    constexpr int kThreads = 256;
    rmsnorm_fp16_vec8_kernel<false><<<num_tokens, kThreads, 0, stream>>>(
        nullptr, x, weight, y, hidden_size, eps);
    CUDA_CHECK(cudaGetLastError());
}


void launch_fp32_to_fp16(
    const float* src,
    half* dst,
    int64_t total_elems,
    cudaStream_t stream) {
    if (total_elems <= 0) return;
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total_elems + kThreads - 1) / kThreads);
    fp32_to_fp16_kernel<<<blocks, kThreads, 0, stream>>>(src, dst, total_elems);
    CUDA_CHECK(cudaGetLastError());
}

void launch_fused_add_rmsnorm_fp16(
    half* residual,
    const half* x,
    const half* weight,
    half* y,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    if ((hidden_size % 8) != 0) {
        throw std::invalid_argument("launch_fused_add_rmsnorm_fp16 requires hidden_size % 8 == 0");
    }
    constexpr int kThreads = 256;
    rmsnorm_fp16_vec8_kernel<true><<<num_tokens, kThreads, 0, stream>>>(
        residual, x, weight, y, hidden_size, eps);
    CUDA_CHECK(cudaGetLastError());
}

void launch_swiglu_fp16(
    const half* gate,
    const half* up,
    half* out,
    int64_t total_elems,
    cudaStream_t stream) {
    if (total_elems <= 0) return;
    if ((total_elems % 8) != 0) {
        throw std::invalid_argument("launch_swiglu_fp16 requires total_elems % 8 == 0");
    }
    const int64_t total_vec8 = total_elems >> 3;
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total_vec8 + kThreads - 1) / kThreads);
    swiglu_fp16_vec8_kernel<<<blocks, kThreads, 0, stream>>>(gate, up, out, total_vec8);
    CUDA_CHECK(cudaGetLastError());
}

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
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    if (sec_t + sec_h + sec_w != head_dim / 2) {
        throw std::invalid_argument("launch_mrope_fp16: mrope_section sum != head_dim / 2");
    }
    constexpr int kThreads = 256;
    mrope_fp16_kernel<<<num_tokens, kThreads, 0, stream>>>(
        q, k, pos_ids, num_tokens, num_q_heads, num_kv_heads, head_dim, rope_theta, sec_t, sec_h);
    CUDA_CHECK(cudaGetLastError());
}


}  // namespace vlm::kernels