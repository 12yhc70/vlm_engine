#include "vlm/kernels/w4a16_gemv.cuh"
#include "vlm/core/cuda_utils.hpp"
#include <stdexcept>
namespace vlm::kernels{
namespace{
    __device__ __forceinline__ float warp_reduce_sum(float val) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
            }
            return val;        
        }
    __device__ __forceinline__ float dot_u32_with_x8(uint32_t packed, const uint4& xv){
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            //一次把2个half转成2个float
            const float2 xf = __half22float2(xh[j]);
            //分别解包第2*j和第2*j+1个4-bit权重，减去零点 8
            const float w0 = static_cast<float>((packed >> (8 * j)) & 0xFu) - 8.0f;
            const float w1 = static_cast<float>((packed >> (4 + 8 * j)) & 0xFu) - 8.0f;
            sum += w0 * xf.x + w1 * xf.y;
        }
        return sum;
    }

// V1: 1 Warp(32 threads) per output row, 4 Warps(128 threads) per Block
    __global__ void w4a16_gemv_kernel(
        const half* __restrict__ x,
        const uint32_t* __restrict__ qweight,
        const half* __restrict__ scales,
        const half* __restrict__ bias,
        half* __restrict__ y,
        int N,
        int K,
        int group_size) {
        const int lane = threadIdx.x & 31;
        const int warp_in_block = threadIdx.x >> 5;
        const int row = blockIdx.x * 4 + warp_in_block;
        if (row >= N) return;

        const int k_packs = K >> 3;
        const int num_groups = K / group_size;

        const uint32_t* qw_row = qweight + static_cast<int64_t>(row) * k_packs;
        const half* sc_row = scales + static_cast<int64_t>(row) * num_groups;

        float acc = 0.0f;
        // for (int p = lane; p < k_packs; p += 32) {
        //     const uint32_t packed = qw_row[p];
        //     const int k0 = p * 8;
        //     const float s = __half2float(sc_row[k0 / group_size]);

        //     #pragma unroll
        //     for (int i = 0; i < 8; ++i) {
        //         const float w = (static_cast<float>((packed >> (4 * i)) & 0xFu) - 8.0f) * s;
        //         acc += w * __half2float(x[k0 + i]);
        //     }
        // }
        // V1.5：保留 V1 的高 Occupancy，只做无副作用优化（x 用 uint4 + 位移去整除 + 外提 scale）
        const uint4* x_vec8 = reinterpret_cast<const uint4*>(x);
        for (int p = lane; p < k_packs; p += 32) {
            const uint32_t packed = qw_row[p];                 // 1 个 uint32_t = 8 个 INT4
            const float s = __half2float(sc_row[(p << 3) >> 7]); // 等价于 (p * 8) / 128，零除法
            acc += dot_u32_with_x8(packed, x_vec8[p]) * s;     // 1 次 uint4 读 8 个 x，外提 scale
        }

        acc = warp_reduce_sum(acc);

        if (lane == 0) {
            if (bias != nullptr) {
                acc += __half2float(bias[row]);
            }
            y[row] = __float2half(acc);
        }
    }
// Prefill 专用：每个线程解包 1 个 uint32_t（8 个 INT4），用 uint4 一次写出 8 个 half
__global__ void dequant_w4_to_fp16_kernel(
    const uint32_t* __restrict__ qweight,
    const half* __restrict__ scales,
    half* __restrict__ out_fp16,
    int N,
    int K,
    int group_size) {
    const int k_packs = K >> 3;
    const int num_groups = K / group_size;
    const int64_t total_packs = static_cast<int64_t>(N) * k_packs;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_packs) return;

    const int row = static_cast<int>(idx / k_packs);
    const int p   = static_cast<int>(idx - static_cast<int64_t>(row) * k_packs);
    const uint32_t packed = qweight[idx];
    const float s = __half2float(scales[static_cast<int64_t>(row) * num_groups + (p * 8) / group_size]);

    uint4 out_vec;
    half2* oh = reinterpret_cast<half2*>(&out_vec);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float w0 = (static_cast<float>((packed >> (8 * j)) & 0xFu) - 8.0f) * s;
        const float w1 = (static_cast<float>((packed >> (8 * j + 4)) & 0xFu) - 8.0f) * s;
        oh[j] = __floats2half2_rn(w0, w1);
    }
    reinterpret_cast<uint4*>(out_fp16)[idx] = out_vec;
}

// 批量给 y[num_tokens, N] 逐行加上 bias[N]
__global__ void add_bias_fp16_kernel(
    half* __restrict__ y,
    const half* __restrict__ bias,
    int num_tokens,
    int N) {
    const int64_t total = static_cast<int64_t>(num_tokens) * N;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % N);
    y[idx] = __float2half(__half2float(y[idx]) + __half2float(bias[col]));
}
} //namespace

void launch_w4a16_gemv_fp16(
        const half* x,
        const uint32_t* qweight,
        const half* scales,
        const half* bias,
        half* y,
        int N,
        int K,
        int group_size,
        cudaStream_t stream) {
        if ((K % 8) != 0 || (K % group_size) != 0) {
            throw std::invalid_argument("launch_w4a16_gemv_fp16: K must be divisible by 8 and group_size");
        }
        constexpr int kWarpsPerBlock = 4;
        constexpr int kThreads = kWarpsPerBlock * 32;  // 128
        const int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
        w4a16_gemv_kernel<<<blocks, kThreads, 0, stream>>>(x, qweight, scales, bias, y, N, K, group_size);
        CUDA_CHECK(cudaGetLastError());
    }

void launch_dequant_w4_to_fp16(
    const uint32_t* qweight,
    const half* scales,
    half* out_fp16,
    int N,
    int K,
    int group_size,
    cudaStream_t stream) {
    if ((K % 8) != 0 || (K % group_size) != 0) {
        throw std::invalid_argument("launch_dequant_w4_to_fp16: K 必须能被 8 和 group_size 整除");
    }
    const int64_t total_packs = static_cast<int64_t>(N) * (K >> 3);
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total_packs + kThreads - 1) / kThreads);
    dequant_w4_to_fp16_kernel<<<blocks, kThreads, 0, stream>>>(
        qweight, scales, out_fp16, N, K, group_size);
    CUDA_CHECK(cudaGetLastError());
}

void launch_add_bias_fp16(
    half* y,
    const half* bias,
    int num_tokens,
    int N,
    cudaStream_t stream) {
    if (bias == nullptr || num_tokens <= 0) return;
    const int64_t total = static_cast<int64_t>(num_tokens) * N;
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    add_bias_fp16_kernel<<<blocks, kThreads, 0, stream>>>(y, bias, num_tokens, N);
    CUDA_CHECK(cudaGetLastError());
}
}  // namespace vlm::kernels