#include "vlm/llm/qwen25_vl_llm_runner.hpp"

#include "vlm/kernels/attention_kernels.cuh"
#include "vlm/kernels/elementwise_kernels.cuh"
#include "vlm/kernels/lm_head_kernels.cuh"
#include "vlm/kernels/w4a16_gemv.cuh"

#include <sstream>
#include <stdexcept>
#include <string>

#define CUBLAS_CHECK(call)                                                         \
    do {                                                                           \
        cublasStatus_t st__ = (call);                                              \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                       \
            std::ostringstream oss__;                                              \
            oss__ << "cuBLAS error at " << __FILE__ << ":" << __LINE__             \
                  << " (status=" << static_cast<int>(st__) << ")";                 \
            throw std::runtime_error(oss__.str());                                 \
        }                                                                          \
    } while (0)

namespace vlm {

namespace {

inline void run_w4_linear(
    const half* d_x,
    const W4LinearWeights& w,
    half* d_y,
    cudaStream_t stream) {
    kernels::launch_w4a16_gemv_fp16(
        d_x,
        w.qweight,
        reinterpret_cast<const half*>(w.scales),
        reinterpret_cast<const half*>(w.bias),
        d_y,
        static_cast<int>(w.out_features),
        static_cast<int>(w.in_features),
        static_cast<int>(w.group_size),
        stream);
}

}  // 匿名命名空间结束

Qwen25VLLlmRunner::Qwen25VLLlmRunner(const std::string& weight_bin_path, int max_seq_len)
    : loader_(weight_bin_path), max_seq_len_(max_seq_len) {
    CUBLAS_CHECK(cublasCreate(&cublas_handle_));
    CUBLAS_CHECK(cublasSetStream(cublas_handle_, stream_.get()));

    const auto& h = loader_.header();
    const int num_layers = static_cast<int>(h.num_hidden_layers);
    const int hidden = static_cast<int>(h.hidden_size);
    const int inter = static_cast<int>(h.intermediate_size);
    const int vocab = static_cast<int>(h.vocab_size);
    const int kv_heads = static_cast<int>(h.num_key_value_heads);
    const int head_dim = static_cast<int>(h.head_dim);
    const int kv_dim = kv_heads * head_dim;

    // 1. 绑定词表与最终 Norm 权重指针
    embed_tokens_ = reinterpret_cast<const half*>(
        loader_.get_ptr<uint16_t>("model.embed_tokens.weight", TensorDType::kFP16));
    final_norm_ = reinterpret_cast<const half*>(
        loader_.get_ptr<uint16_t>("model.norm.weight", TensorDType::kFP16));

    // 2. 一次性绑定全部 36 层权重指针
    layers_.resize(num_layers);
    for (int l = 0; l < num_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l);
        auto& lw = layers_[l];
        lw.input_layernorm = reinterpret_cast<const half*>(
            loader_.get_ptr<uint16_t>(p + ".input_layernorm.weight", TensorDType::kFP16));
        lw.post_attention_layernorm = reinterpret_cast<const half*>(
            loader_.get_ptr<uint16_t>(p + ".post_attention_layernorm.weight", TensorDType::kFP16));
        lw.q_proj = loader_.get_w4_linear(p + ".self_attn.q_proj");
        lw.k_proj = loader_.get_w4_linear(p + ".self_attn.k_proj");
        lw.v_proj = loader_.get_w4_linear(p + ".self_attn.v_proj");
        lw.o_proj = loader_.get_w4_linear(p + ".self_attn.o_proj");
        lw.gate_proj = loader_.get_w4_linear(p + ".mlp.gate_proj");
        lw.up_proj = loader_.get_w4_linear(p + ".mlp.up_proj");
        lw.down_proj = loader_.get_w4_linear(p + ".mlp.down_proj");
    }

    // 3. 预分配 36 层 KV Cache（连续整块显存）
    kv_layer_elems_ = static_cast<size_t>(kv_heads) * max_seq_len_ * head_dim;
    d_k_cache_.resize(static_cast<size_t>(num_layers) * kv_layer_elems_);
    d_v_cache_.resize(static_cast<size_t>(num_layers) * kv_layer_elems_);

    // 4. 预分配 Decode 固定工作区 + Prefill 共享反量化权重区（最大 11008 * 2048 FP16 ≈ 43 MB）
    d_hidden_.resize(hidden);
    d_norm_.resize(hidden);
    d_q_.resize(hidden);
    d_k_.resize(kv_dim);
    d_v_.resize(kv_dim);
    d_attn_out_.resize(hidden);
    d_proj_out_.resize(hidden);
    d_gate_.resize(inter);
    d_up_.resize(inter);
    d_logits_.resize(vocab);
    d_token_id_.resize(1);
    d_pos_ids_.resize(3);
    d_next_token_.resize(1);
    d_step_meta_.resize(5);

    d_w_fp16_.resize(static_cast<size_t>(inter) * hidden);
}

Qwen25VLLlmRunner::~Qwen25VLLlmRunner() {
    if (decode_graph_exec_ != nullptr) {
        cudaGraphExecDestroy(decode_graph_exec_);
        decode_graph_exec_ = nullptr;
    }
    if (decode_graph_ != nullptr) {
        cudaGraphDestroy(decode_graph_);
        decode_graph_ = nullptr;
    }
    if (cublas_handle_ != nullptr) {
        cublasDestroy(cublas_handle_);
        cublas_handle_ = nullptr;
    }
}

void Qwen25VLLlmRunner::ensure_prefill_buffers(int num_tokens) {
    if (num_tokens <= pf_capacity_) return;
    const auto& h = loader_.header();
    const size_t T = static_cast<size_t>(num_tokens);
    const size_t H = static_cast<size_t>(h.hidden_size);
    const size_t I = static_cast<size_t>(h.intermediate_size);
    const size_t KV = static_cast<size_t>(h.num_key_value_heads) * h.head_dim;

    d_pf_hidden_.resize(T * H);
    d_pf_norm_.resize(T * H);
    d_pf_q_.resize(T * H);
    d_pf_k_.resize(T * KV);
    d_pf_v_.resize(T * KV);
    d_pf_attn_.resize(T * H);
    d_pf_proj_.resize(T * H);
    d_pf_gate_.resize(T * I);
    d_pf_up_.resize(T * I);
    d_pf_pos_ids_.resize(3 * T);
    pf_capacity_ = num_tokens;
}

void Qwen25VLLlmRunner::run_w4_gemm_prefill(
    const half* d_x,
    const W4LinearWeights& w,
    half* d_y,
    int num_tokens) {
    const int N = static_cast<int>(w.out_features);
    const int K = static_cast<int>(w.in_features);
    const int G = static_cast<int>(w.group_size);

    // 1. 将该层 W4 权重一次性反量化到共享 FP16 缓冲 d_w_fp16_ [N, K]
    kernels::launch_dequant_w4_to_fp16(
        w.qweight,
        reinterpret_cast<const half*>(w.scales),
        d_w_fp16_.data(),
        N, K, G,
        stream_.get());

    // 2. cuBLAS FP16 Tensor Core GEMM (FP32 内部累加)：
    //    行主序 Y[T, N] = X[T, K] * W[N, K]^T
    //    等价于列主序 Y^T[N, T] = (W^T[K, N])^T * X^T[K, T]
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        cublas_handle_,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N,
        num_tokens,
        K,
        &alpha,
        d_w_fp16_.data(), CUDA_R_16F, K,
        d_x,              CUDA_R_16F, K,
        &beta,
        d_y,              CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    // 3. 若有偏置（q/k/v_proj），批量加偏置
    if (w.bias != nullptr) {
        kernels::launch_add_bias_fp16(
            d_y, reinterpret_cast<const half*>(w.bias), num_tokens, N, stream_.get());
    }
}

int32_t Qwen25VLLlmRunner::forward_prefill_embeds(
    const half* d_embeds_in,
    const int32_t* host_pos_ids,
    int num_tokens,
    bool compute_last_logits) {
    if (num_tokens <= 0) return -1;
    if (cur_pos_ + num_tokens > max_seq_len_) {
        throw std::runtime_error("Qwen25VLLlmRunner: Batched Prefill 超出 max_seq_len");
    }

    ensure_prefill_buffers(num_tokens);

    const auto& h = loader_.header();
    const int num_layers = static_cast<int>(h.num_hidden_layers);
    const int hidden = static_cast<int>(h.hidden_size);
    const int inter = static_cast<int>(h.intermediate_size);
    const int vocab = static_cast<int>(h.vocab_size);
    const int q_heads = static_cast<int>(h.num_attention_heads);
    const int kv_heads = static_cast<int>(h.num_key_value_heads);
    const int head_dim = static_cast<int>(h.head_dim);
    const float eps = h.rms_norm_eps;
    const float rope_theta = h.rope_theta;
    const int sec_t = static_cast<int>(h.mrope_section[0]);
    const int sec_h = static_cast<int>(h.mrope_section[1]);
    const int sec_w = static_cast<int>(h.mrope_section[2]);

    CUDA_CHECK(cudaMemcpyAsync(
        d_pf_hidden_.data(), d_embeds_in,
        static_cast<size_t>(num_tokens) * hidden * sizeof(half),
        cudaMemcpyDeviceToDevice, stream_.get()));
    d_pf_pos_ids_.copy_from_host_async(host_pos_ids, static_cast<size_t>(3) * num_tokens, stream_.get());

    // 第 0 层入口批量 RMSNorm
    kernels::launch_rmsnorm_fp16(
        d_pf_hidden_.data(), layers_[0].input_layernorm, d_pf_norm_.data(),
        num_tokens, hidden, eps, stream_.get());

    // 36 层 Batched Prefill（每层权重仅读取 1 次，全 Tensor Core GEMM！）
    for (int l = 0; l < num_layers; ++l) {
        const auto& lw = layers_[l];
        half* k_cache_l = d_k_cache_.data() + static_cast<size_t>(l) * kv_layer_elems_;
        half* v_cache_l = d_v_cache_.data() + static_cast<size_t>(l) * kv_layer_elems_;

        run_w4_gemm_prefill(d_pf_norm_.data(), lw.q_proj, d_pf_q_.data(), num_tokens);
        run_w4_gemm_prefill(d_pf_norm_.data(), lw.k_proj, d_pf_k_.data(), num_tokens);
        run_w4_gemm_prefill(d_pf_norm_.data(), lw.v_proj, d_pf_v_.data(), num_tokens);

        // 批量 3D M-RoPE
        kernels::launch_mrope_fp16(
            d_pf_q_.data(), d_pf_k_.data(), d_pf_pos_ids_.data(),
            num_tokens, q_heads, kv_heads, head_dim, rope_theta, sec_t, sec_h, sec_w, stream_.get());

        // 批量写入 KV Cache[cur_pos_ .. cur_pos_ + num_tokens)
        kernels::launch_kv_cache_append_fp16(
            d_pf_k_.data(), d_pf_v_.data(), k_cache_l, v_cache_l,
            num_tokens, kv_heads, head_dim, max_seq_len_, cur_pos_, stream_.get());

        // 批量 Causal GQA Attention（Online Softmax）
        kernels::launch_gqa_prefill_attention_fp16(
            d_pf_q_.data(), k_cache_l, v_cache_l, d_pf_attn_.data(),
            num_tokens, q_heads, kv_heads, head_dim, max_seq_len_, cur_pos_, stream_.get());

        // O_proj Tensor Core GEMM
        run_w4_gemm_prefill(d_pf_attn_.data(), lw.o_proj, d_pf_proj_.data(), num_tokens);

        // 批量融合残差 1 + Post-Attention RMSNorm
        kernels::launch_fused_add_rmsnorm_fp16(
            d_pf_hidden_.data(), d_pf_proj_.data(), lw.post_attention_layernorm, d_pf_norm_.data(),
            num_tokens, hidden, eps, stream_.get());

        // SwiGLU MLP Tensor Core GEMM
        run_w4_gemm_prefill(d_pf_norm_.data(), lw.gate_proj, d_pf_gate_.data(), num_tokens);
        run_w4_gemm_prefill(d_pf_norm_.data(), lw.up_proj, d_pf_up_.data(), num_tokens);
        kernels::launch_swiglu_fp16(
            d_pf_gate_.data(), d_pf_up_.data(), d_pf_gate_.data(),
            static_cast<int64_t>(num_tokens) * inter, stream_.get());
        run_w4_gemm_prefill(d_pf_gate_.data(), lw.down_proj, d_pf_proj_.data(), num_tokens);

        // 批量融合残差 2 + 下一层 Norm（或 final_norm）
        const half* next_norm_w = (l + 1 < num_layers)
            ? layers_[l + 1].input_layernorm
            : final_norm_;
        kernels::launch_fused_add_rmsnorm_fp16(
            d_pf_hidden_.data(), d_pf_proj_.data(), next_norm_w, d_pf_norm_.data(),
            num_tokens, hidden, eps, stream_.get());
    }

    cur_pos_ += num_tokens;

    if (!compute_last_logits) {
        return -1;
    }

    // 仅对最后一个 token 跑 lm_head + Argmax
    const half* last_norm = d_pf_norm_.data() + static_cast<size_t>(num_tokens - 1) * hidden;
    kernels::launch_fp16_gemv_to_fp32(
        last_norm, embed_tokens_, d_logits_.data(), vocab, hidden, stream_.get());
    kernels::launch_argmax_fp32(d_logits_.data(), d_next_token_.data(), vocab, stream_.get());

    int32_t next_id = -1;
    d_next_token_.copy_to_host_async(&next_id, 1, stream_.get());
    stream_.synchronize();
    return next_id;
}

void Qwen25VLLlmRunner::enqueue_decode_graph_body() {
    const auto& h = loader_.header();
    const int num_layers = static_cast<int>(h.num_hidden_layers);
    const int hidden = static_cast<int>(h.hidden_size);
    const int inter = static_cast<int>(h.intermediate_size);
    const int vocab = static_cast<int>(h.vocab_size);
    const int q_heads = static_cast<int>(h.num_attention_heads);
    const int kv_heads = static_cast<int>(h.num_key_value_heads);
    const int head_dim = static_cast<int>(h.head_dim);
    const float eps = h.rms_norm_eps;
    const float rope_theta = h.rope_theta;
    const int sec_t = static_cast<int>(h.mrope_section[0]);
    const int sec_h = static_cast<int>(h.mrope_section[1]);
    const int sec_w = static_cast<int>(h.mrope_section[2]);

    const int32_t* d_tok_ptr = d_step_meta_.data();      // [0] token_id
    const int32_t* d_pos_ptr = d_step_meta_.data() + 1;  // [1..3] pos_t, pos_h, pos_w
    const int32_t* d_cur_ptr = d_step_meta_.data() + 4;  // [4] cur_pos

    kernels::launch_embedding_lookup_fp16(
        d_tok_ptr, embed_tokens_, d_hidden_.data(), 1, hidden, stream_.get());

    kernels::launch_rmsnorm_fp16(
        d_hidden_.data(), layers_[0].input_layernorm, d_norm_.data(), 1, hidden, eps, stream_.get());

    for (int l = 0; l < num_layers; ++l) {
        const auto& lw = layers_[l];
        half* k_cache_l = d_k_cache_.data() + static_cast<size_t>(l) * kv_layer_elems_;
        half* v_cache_l = d_v_cache_.data() + static_cast<size_t>(l) * kv_layer_elems_;

        run_w4_linear(d_norm_.data(), lw.q_proj, d_q_.data(), stream_.get());
        run_w4_linear(d_norm_.data(), lw.k_proj, d_k_.data(), stream_.get());
        run_w4_linear(d_norm_.data(), lw.v_proj, d_v_.data(), stream_.get());

        kernels::launch_mrope_fp16(
            d_q_.data(), d_k_.data(), d_pos_ptr,
            1, q_heads, kv_heads, head_dim, rope_theta, sec_t, sec_h, sec_w, stream_.get());

        kernels::launch_kv_cache_append_indirect_fp16(
            d_k_.data(), d_v_.data(), k_cache_l, v_cache_l,
            kv_heads, head_dim, max_seq_len_, d_cur_ptr, stream_.get());

        kernels::launch_gqa_decode_attention_indirect_fp16(
            d_q_.data(), k_cache_l, v_cache_l, d_attn_out_.data(),
            q_heads, kv_heads, head_dim, max_seq_len_, d_cur_ptr, stream_.get());

        run_w4_linear(d_attn_out_.data(), lw.o_proj, d_proj_out_.data(), stream_.get());

        kernels::launch_fused_add_rmsnorm_fp16(
            d_hidden_.data(), d_proj_out_.data(), lw.post_attention_layernorm, d_norm_.data(),
            1, hidden, eps, stream_.get());

        run_w4_linear(d_norm_.data(), lw.gate_proj, d_gate_.data(), stream_.get());
        run_w4_linear(d_norm_.data(), lw.up_proj, d_up_.data(), stream_.get());
        kernels::launch_swiglu_fp16(d_gate_.data(), d_up_.data(), d_gate_.data(), inter, stream_.get());
        run_w4_linear(d_gate_.data(), lw.down_proj, d_proj_out_.data(), stream_.get());

        const half* next_norm_w = (l + 1 < num_layers)
            ? layers_[l + 1].input_layernorm
            : final_norm_;
        kernels::launch_fused_add_rmsnorm_fp16(
            d_hidden_.data(), d_proj_out_.data(), next_norm_w, d_norm_.data(),
            1, hidden, eps, stream_.get());
    }

    kernels::launch_fp16_gemv_to_fp32(
        d_norm_.data(), embed_tokens_, d_logits_.data(), vocab, hidden, stream_.get());
    kernels::launch_argmax_fp32(d_logits_.data(), d_next_token_.data(), vocab, stream_.get());
}

int32_t Qwen25VLLlmRunner::forward_token(
    int32_t token_id,
    int32_t pos_t,
    int32_t pos_h,
    int32_t pos_w,
    bool compute_logits) {
    // Decode 高速路径：使用 CUDA Graph 将 36 层 ~435 个 Kernel 合并为单次发射
    if (use_cuda_graph_ && compute_logits) {
        if (cur_pos_ >= max_seq_len_) {
            throw std::runtime_error("Qwen25VLLlmRunner: KV Cache 已满（达到 max_seq_len）");
        }
        const int32_t meta[5] = {token_id, pos_t, pos_h, pos_w, cur_pos_};
        d_step_meta_.copy_from_host_async(meta, 5, stream_.get());

        if (decode_graph_exec_ == nullptr) {
            CUDA_CHECK(cudaStreamBeginCapture(stream_.get(), cudaStreamCaptureModeGlobal));
            enqueue_decode_graph_body();
            CUDA_CHECK(cudaStreamEndCapture(stream_.get(), &decode_graph_));
            CUDA_CHECK(cudaGraphInstantiate(&decode_graph_exec_, decode_graph_, nullptr, nullptr, 0));
        }

        CUDA_CHECK(cudaGraphLaunch(decode_graph_exec_, stream_.get()));
        int32_t next_id = -1;
        d_next_token_.copy_to_host_async(&next_id, 1, stream_.get());
        stream_.synchronize();
        ++cur_pos_;
        return next_id;
    }

    const int hidden = static_cast<int>(loader_.header().hidden_size);
    d_token_id_.copy_from_host_async(&token_id, 1, stream_.get());
    kernels::launch_embedding_lookup_fp16(
        d_token_id_.data(), embed_tokens_, d_hidden_.data(), 1, hidden, stream_.get());
    return run_layers_from_hidden(pos_t, pos_h, pos_w, compute_logits);
}

int32_t Qwen25VLLlmRunner::forward_embed(
    const half* d_embed_in,
    int32_t pos_t,
    int32_t pos_h,
    int32_t pos_w,
    bool compute_logits) {
    const int hidden = static_cast<int>(loader_.header().hidden_size);
    CUDA_CHECK(cudaMemcpyAsync(
        d_hidden_.data(), d_embed_in, static_cast<size_t>(hidden) * sizeof(half),
        cudaMemcpyDeviceToDevice, stream_.get()));
    return run_layers_from_hidden(pos_t, pos_h, pos_w, compute_logits);
}

int32_t Qwen25VLLlmRunner::run_layers_from_hidden(
    int32_t pos_t,
    int32_t pos_h,
    int32_t pos_w,
    bool compute_logits) {
    if (cur_pos_ >= max_seq_len_) {
        throw std::runtime_error("Qwen25VLLlmRunner: KV Cache 已满（达到 max_seq_len）");
    }

    const auto& h = loader_.header();
    const int num_layers = static_cast<int>(h.num_hidden_layers);
    const int hidden = static_cast<int>(h.hidden_size);
    const int inter = static_cast<int>(h.intermediate_size);
    const int vocab = static_cast<int>(h.vocab_size);
    const int q_heads = static_cast<int>(h.num_attention_heads);
    const int kv_heads = static_cast<int>(h.num_key_value_heads);
    const int head_dim = static_cast<int>(h.head_dim);
    const float eps = h.rms_norm_eps;
    const float rope_theta = h.rope_theta;
    const int sec_t = static_cast<int>(h.mrope_section[0]);
    const int sec_h = static_cast<int>(h.mrope_section[1]);
    const int sec_w = static_cast<int>(h.mrope_section[2]);

    const int32_t host_pos[3] = {pos_t, pos_h, pos_w};
    d_pos_ids_.copy_from_host_async(host_pos, 3, stream_.get());

    const int seq_len = cur_pos_ + 1;

    kernels::launch_rmsnorm_fp16(
        d_hidden_.data(), layers_[0].input_layernorm, d_norm_.data(), 1, hidden, eps, stream_.get());

    for (int l = 0; l < num_layers; ++l) {
        const auto& lw = layers_[l];
        half* k_cache_l = d_k_cache_.data() + static_cast<size_t>(l) * kv_layer_elems_;
        half* v_cache_l = d_v_cache_.data() + static_cast<size_t>(l) * kv_layer_elems_;

        run_w4_linear(d_norm_.data(), lw.q_proj, d_q_.data(), stream_.get());
        run_w4_linear(d_norm_.data(), lw.k_proj, d_k_.data(), stream_.get());
        run_w4_linear(d_norm_.data(), lw.v_proj, d_v_.data(), stream_.get());

        kernels::launch_mrope_fp16(
            d_q_.data(), d_k_.data(), d_pos_ids_.data(),
            1, q_heads, kv_heads, head_dim, rope_theta, sec_t, sec_h, sec_w, stream_.get());

        kernels::launch_kv_cache_append_fp16(
            d_k_.data(), d_v_.data(), k_cache_l, v_cache_l,
            1, kv_heads, head_dim, max_seq_len_, cur_pos_, stream_.get());

        kernels::launch_gqa_decode_attention_fp16(
            d_q_.data(), k_cache_l, v_cache_l, d_attn_out_.data(),
            q_heads, kv_heads, head_dim, max_seq_len_, seq_len, stream_.get());

        run_w4_linear(d_attn_out_.data(), lw.o_proj, d_proj_out_.data(), stream_.get());

        kernels::launch_fused_add_rmsnorm_fp16(
            d_hidden_.data(), d_proj_out_.data(), lw.post_attention_layernorm, d_norm_.data(),
            1, hidden, eps, stream_.get());

        run_w4_linear(d_norm_.data(), lw.gate_proj, d_gate_.data(), stream_.get());
        run_w4_linear(d_norm_.data(), lw.up_proj, d_up_.data(), stream_.get());
        kernels::launch_swiglu_fp16(d_gate_.data(), d_up_.data(), d_gate_.data(), inter, stream_.get());
        run_w4_linear(d_gate_.data(), lw.down_proj, d_proj_out_.data(), stream_.get());

        const half* next_norm_w = (l + 1 < num_layers)
            ? layers_[l + 1].input_layernorm
            : final_norm_;
        kernels::launch_fused_add_rmsnorm_fp16(
            d_hidden_.data(), d_proj_out_.data(), next_norm_w, d_norm_.data(),
            1, hidden, eps, stream_.get());
    }

    ++cur_pos_;

    if (!compute_logits) {
        return -1;
    }

    kernels::launch_fp16_gemv_to_fp32(
        d_norm_.data(), embed_tokens_, d_logits_.data(), vocab, hidden, stream_.get());
    kernels::launch_argmax_fp32(d_logits_.data(), d_next_token_.data(), vocab, stream_.get());

    int32_t next_id = -1;
    d_next_token_.copy_to_host_async(&next_id, 1, stream_.get());
    stream_.synchronize();
    return next_id;
}

}  // namespace vlm
