#pragma once

#include "vlm/core/cuda_utils.hpp"
#include "vlm/core/weight_loader.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <string>
#include <vector>

namespace vlm {

class Qwen25VLLlmRunner {
public:
    Qwen25VLLlmRunner(const std::string& weight_bin_path, int max_seq_len = 2048);
    ~Qwen25VLLlmRunner();

    Qwen25VLLlmRunner(const Qwen25VLLlmRunner&) = delete;
    Qwen25VLLlmRunner& operator=(const Qwen25VLLlmRunner&) = delete;

    // 清空 KV Cache 游标，开始新一轮对话（不重新分配显存）
    void reset() noexcept { cur_pos_ = 0; }

    // 开关 CUDA Graph 加速（默认开启；关闭可做 Eager vs CUDA Graph 公平对比）
    void set_use_cuda_graph(bool enable) noexcept { use_cuda_graph_ = enable; }
    bool use_cuda_graph() const noexcept { return use_cuda_graph_; }

    int cur_pos() const noexcept { return cur_pos_; }
    int max_seq_len() const noexcept { return max_seq_len_; }
    const WeightFileHeader& config() const noexcept { return loader_.header(); }
    const half* embed_tokens_ptr() const noexcept { return embed_tokens_; }

    // 单 token 推进（Decode 阶段走高速 W4A16 GEMV）
    int32_t forward_token(
        int32_t token_id,
        int32_t pos_t,
        int32_t pos_h,
        int32_t pos_w,
        bool compute_logits);

    // 单 token 视觉/外部特征推进
    int32_t forward_embed(
        const half* d_embed_in,
        int32_t pos_t,
        int32_t pos_h,
        int32_t pos_w,
        bool compute_logits);

    // 批量 Prefill（P0 深度优化：W4 反量化 + cuBLAS Tensor Core FP16 GEMM + Causal GQA）
    //   d_embeds_in  : [num_tokens, hidden_size] FP16（GPU 显存）
    //   host_pos_ids : [3 * num_tokens] int32（行 0=T, 行 1=H, 行 2=W）
    //   compute_last_logits = true 时仅对最后一个 token 算 lm_head + Argmax 并返回预测 token_id
    int32_t forward_prefill_embeds(
        const half* d_embeds_in,
        const int32_t* host_pos_ids,
        int num_tokens,
        bool compute_last_logits);

    cudaStream_t stream() const noexcept { return stream_.get(); }

private:
    struct LayerWeights {
        const half* input_layernorm = nullptr;
        const half* post_attention_layernorm = nullptr;
        W4LinearWeights q_proj;
        W4LinearWeights k_proj;
        W4LinearWeights v_proj;
        W4LinearWeights o_proj;
        W4LinearWeights gate_proj;
        W4LinearWeights up_proj;
        W4LinearWeights down_proj;
    };

    int32_t run_layers_from_hidden(
        int32_t pos_t,
        int32_t pos_h,
        int32_t pos_w,
        bool compute_logits);

    void ensure_prefill_buffers(int num_tokens);

    // 发射单步 Decode 全图（供 Eager 执行或 CUDA Graph 捕获复用）
    void enqueue_decode_graph_body();

    void run_w4_gemm_prefill(
        const half* d_x,
        const W4LinearWeights& w,
        half* d_y,
        int num_tokens);

    WeightLoader loader_;
    CudaStream stream_;
    cublasHandle_t cublas_handle_ = nullptr;
    int max_seq_len_ = 2048;
    int cur_pos_ = 0;

    // CUDA Graph 状态（将 Decode 阶段 ~435 个 Kernel 捕获为单次 Launch）
    bool use_cuda_graph_ = true;
    cudaGraph_t decode_graph_ = nullptr;
    cudaGraphExec_t decode_graph_exec_ = nullptr;
    DeviceBuffer<int32_t> d_step_meta_;  // [5]: {token_id, pos_t, pos_h, pos_w, cur_pos}

    // 模型权重指针缓存
    const half* embed_tokens_ = nullptr;
    const half* final_norm_ = nullptr;
    std::vector<LayerWeights> layers_;

    // 36 层连续 KV Cache
    size_t kv_layer_elems_ = 0;
    DeviceBuffer<half> d_k_cache_;
    DeviceBuffer<half> d_v_cache_;

    // Decode 固定工作区
    DeviceBuffer<half> d_hidden_;
    DeviceBuffer<half> d_norm_;
    DeviceBuffer<half> d_q_;
    DeviceBuffer<half> d_k_;
    DeviceBuffer<half> d_v_;
    DeviceBuffer<half> d_attn_out_;
    DeviceBuffer<half> d_proj_out_;
    DeviceBuffer<half> d_gate_;
    DeviceBuffer<half> d_up_;
    DeviceBuffer<float> d_logits_;
    DeviceBuffer<int32_t> d_token_id_;
    DeviceBuffer<int32_t> d_pos_ids_;
    DeviceBuffer<int32_t> d_next_token_;

    // Batched Prefill 共享反量化权重缓冲（最大 [11008, 2048] FP16 ≈ 43 MB）与激活缓冲
    int pf_capacity_ = 0;
    DeviceBuffer<half> d_w_fp16_;
    DeviceBuffer<half> d_pf_hidden_;
    DeviceBuffer<half> d_pf_norm_;
    DeviceBuffer<half> d_pf_q_;
    DeviceBuffer<half> d_pf_k_;
    DeviceBuffer<half> d_pf_v_;
    DeviceBuffer<half> d_pf_attn_;
    DeviceBuffer<half> d_pf_proj_;
    DeviceBuffer<half> d_pf_gate_;
    DeviceBuffer<half> d_pf_up_;
    DeviceBuffer<int32_t> d_pf_pos_ids_;
};

}  // namespace vlm
