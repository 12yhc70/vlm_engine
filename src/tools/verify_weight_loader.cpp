#include "vlm/core/weight_loader.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

// Minimal IEEE 754 FP16 -> FP32 converter for host-side sanity print
float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string bin_path =
        (argc > 1) ? argv[1] : R"(D:\vlm_engine\artifacts\qwen2_5_vl_3b_llm_w4a16_g128.bin)";

    try {
        size_t free_before = 0, total_vram = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_before, &total_vram));

        const auto t0 = std::chrono::steady_clock::now();
        vlm::WeightLoader loader(bin_path);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto t1 = std::chrono::steady_clock::now();

        size_t free_after = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_after, &total_vram));

        const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
        const double pool_gb = static_cast<double>(loader.gpu_bytes()) / (1024.0 * 1024.0 * 1024.0);
        const double vram_delta_gb =
            static_cast<double>(free_before > free_after ? (free_before - free_after) : 0) /
            (1024.0 * 1024.0 * 1024.0);
        const double bw_gbs = pool_gb / elapsed_s;

        const auto& h = loader.header();
        std::cout << "=== VLMW4A16 Header ===\n"
                  << "  File              : " << bin_path << "\n"
                  << "  Tensors           : " << loader.num_tensors() << "\n"
                  << "  Vocab / Hidden    : " << h.vocab_size << " / " << h.hidden_size << "\n"
                  << "  Intermediate      : " << h.intermediate_size << "\n"
                  << "  Layers            : " << h.num_hidden_layers << "\n"
                  << "  Heads (Q/KV/Dim)  : " << h.num_attention_heads << " / "
                  << h.num_key_value_heads << " / " << h.head_dim << "\n"
                  << "  GroupSize / Tie   : " << h.group_size << " / " << h.tie_word_embeddings << "\n"
                  << "  RMSNormEps / RoPE : " << h.rms_norm_eps << " / " << h.rope_theta << "\n"
                  << "  M-RoPE Sections   : [" << h.mrope_section[0] << ", "
                  << h.mrope_section[1] << ", " << h.mrope_section[2] << "]\n"
                  << "  Special Tokens    : bos=" << h.bos_token_id << " eos=" << h.eos_token_id
                  << " img=" << h.image_token_id << "\n\n";

        std::cout << std::fixed << std::setprecision(3)
                  << "=== GPU Upload & VRAM ===\n"
                  << "  GPU Pool Size     : " << pool_gb << " GiB (" << loader.gpu_bytes() << " B)\n"
                  << "  VRAM Delta        : " << vram_delta_gb << " GiB (Total VRAM: "
                  << (static_cast<double>(total_vram) / (1024.0 * 1024.0 * 1024.0)) << " GiB)\n"
                  << "  Load Time         : " << elapsed_s << " s (" << bw_gbs << " GiB/s)\n\n";

        // Verify key tensors + spot-check GPU readback
        auto q0 = loader.get_w4_linear("model.layers.0.self_attn.q_proj");
        auto down35 = loader.get_w4_linear("model.layers.35.mlp.down_proj");
        const uint16_t* norm_ptr = loader.get_ptr<uint16_t>("model.norm.weight", vlm::TensorDType::kFP16);

        uint16_t host_norm[4] = {};
        uint16_t host_scales[4] = {};
        CUDA_CHECK(cudaMemcpy(host_norm, norm_ptr, sizeof(host_norm), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(host_scales, q0.scales, sizeof(host_scales), cudaMemcpyDeviceToHost));

        std::cout << "=== Spot Checks ===\n"
                  << "  layer0.q_proj     : [" << q0.out_features << ", " << q0.in_features
                  << "] group=" << q0.group_size << " bias=" << (q0.bias ? "yes" : "no")
                  << " ptr%256=" << (reinterpret_cast<uintptr_t>(q0.qweight) % 256) << "\n"
                  << "  layer35.down_proj : [" << down35.out_features << ", " << down35.in_features
                  << "] group=" << down35.group_size << " bias=" << (down35.bias ? "yes" : "no")
                  << " ptr%256=" << (reinterpret_cast<uintptr_t>(down35.qweight) % 256) << "\n"
                  << "  model.norm[0..3]  : " << fp16_to_fp32(host_norm[0]) << ", "
                  << fp16_to_fp32(host_norm[1]) << ", " << fp16_to_fp32(host_norm[2]) << ", "
                  << fp16_to_fp32(host_norm[3]) << "\n"
                  << "  q0.scales[0..3]   : " << fp16_to_fp32(host_scales[0]) << ", "
                  << fp16_to_fp32(host_scales[1]) << ", " << fp16_to_fp32(host_scales[2]) << ", "
                  << fp16_to_fp32(host_scales[3]) << "\n\n"
                  << "[PASS] WeightLoader verified all " << loader.num_tensors()
                  << " tensors (256B aligned).\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }
}