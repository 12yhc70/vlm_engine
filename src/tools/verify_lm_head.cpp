#include "vlm/core/cuda_utils.hpp"
#include "vlm/core/weight_loader.hpp"
#include "vlm/kernels/lm_head_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::string bin_path =
        (argc > 1) ? argv[1] : R"(D:\vlm_engine\artifacts\qwen2_5_vl_3b_llm_w4a16_g128.bin)";
    try {
        vlm::WeightLoader loader(bin_path);
        const auto& hdr = loader.header();
        const int V = static_cast<int>(hdr.vocab_size);   // 151936
        const int H = static_cast<int>(hdr.hidden_size);  // 2048

        const half* d_embed = reinterpret_cast<const half*>(
            loader.get_ptr<uint16_t>("model.embed_tokens.weight", vlm::TensorDType::kFP16));

        vlm::CudaStream stream;
        bool all_pass = true;

        // 1. 验证 Embedding 查表（抽查 4 个真实 token ID）
        {
            const std::vector<int32_t> h_ids = {151643, 151655, 100, V - 1};
            const int T = static_cast<int>(h_ids.size());
            vlm::DeviceBuffer<int32_t> d_ids(T);
            vlm::DeviceBuffer<half> d_emb_out(static_cast<size_t>(T) * H);

            d_ids.copy_from_host_async(h_ids.data(), T, stream.get());
            vlm::kernels::launch_embedding_lookup_fp16(
                d_ids.data(), d_embed, d_emb_out.data(), T, H, stream.get());
            stream.synchronize();

            std::vector<half> h_emb_out(static_cast<size_t>(T) * H);
            d_emb_out.copy_to_host(h_emb_out.data(), h_emb_out.size());

            // 逐行直接从显存回读对应行做比特级比对
            bool emb_ok = true;
            std::vector<half> h_ref_row(H);
            for (int t = 0; t < T; ++t) {
                CUDA_CHECK(cudaMemcpy(
                    h_ref_row.data(),
                    d_embed + static_cast<int64_t>(h_ids[t]) * H,
                    H * sizeof(half),
                    cudaMemcpyDeviceToHost));
                for (int c = 0; c < H; ++c) {
                    if (__half2float(h_emb_out[t * H + c]) != __half2float(h_ref_row[c])) {
                        emb_ok = false;
                        break;
                    }
                }
            }
            all_pass = all_pass && emb_ok;
            std::cout << "[" << (emb_ok ? "PASS" : "FAIL")
                      << "] Embedding Lookup (4 tokens, exact bit match)\n";
        }

        // 2. 验证 FP16 lm_head GEMV [151936 x 2048] + GPU Argmax
        {
            std::mt19937 rng(42);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<half> h_x(H);
            for (int i = 0; i < H; ++i) h_x[i] = __float2half(dist(rng));

            vlm::DeviceBuffer<half> d_x(H);
            vlm::DeviceBuffer<float> d_logits(V);
            vlm::DeviceBuffer<int32_t> d_argmax(1);

            d_x.copy_from_host_async(h_x.data(), H, stream.get());
            vlm::kernels::launch_fp16_gemv_to_fp32(
                d_x.data(), d_embed, d_logits.data(), V, H, stream.get());
            vlm::kernels::launch_argmax_fp32(
                d_logits.data(), d_argmax.data(), V, stream.get());
            stream.synchronize();

            std::vector<float> h_logits(V);
            int32_t gpu_best_id = -1;
            d_logits.copy_to_host(h_logits.data(), V);
            d_argmax.copy_to_host(&gpu_best_id, 1);

            // 抽查前 256 行与最后 256 行的 CPU FP64 点积精度
            double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
            std::vector<half> h_row(H);
            auto check_row = [&](int r) {
                CUDA_CHECK(cudaMemcpy(
                    h_row.data(), d_embed + static_cast<int64_t>(r) * H,
                    H * sizeof(half), cudaMemcpyDeviceToHost));
                double ref = 0.0;
                for (int c = 0; c < H; ++c) {
                    ref += static_cast<double>(__half2float(h_row[c])) *
                           static_cast<double>(__half2float(h_x[c]));
                }
                const double g = static_cast<double>(h_logits[r]);
                dot += g * ref;
                na += g * g;
                nb += ref * ref;
                max_err = std::max(max_err, std::abs(g - ref));
            };
            for (int r = 0; r < 256; ++r) check_row(r);
            for (int r = V - 256; r < V; ++r) check_row(r);
            const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);

            // 校验 Argmax（与 CPU 遍历全部 151936 个 logits 对比）
            const int32_t cpu_best_id = static_cast<int32_t>(
                std::distance(h_logits.begin(), std::max_element(h_logits.begin(), h_logits.end())));
            const bool argmax_ok = (gpu_best_id == cpu_best_id);

            // 压测真实 GDDR6 带宽（622 MB 远超 32 MB L2 Cache，测出真实物理带宽！）
            vlm::CudaEvent t0, t1;
            t0.record(stream.get());
            constexpr int kIters = 50;
            for (int it = 0; it < kIters; ++it) {
                vlm::kernels::launch_fp16_gemv_to_fp32(
                    d_x.data(), d_embed, d_logits.data(), V, H, stream.get());
            }
            t1.record(stream.get());
            t1.synchronize();
            const float ms = vlm::CudaEvent::elapsed_ms(t0, t1) / kIters;
            const double bytes = static_cast<double>(V) * H * 2.0 + H * 2.0 + V * 4.0;
            const double bw_gbs = (bytes / 1e9) / (ms / 1e3);

            const bool gemv_ok = (cos_sim >= 0.999999 && max_err < 1e-3);
            all_pass = all_pass && gemv_ok && argmax_ok;

            std::cout << std::fixed << std::setprecision(6)
                      << "[" << (gemv_ok ? "PASS" : "FAIL") << "] FP16 lm_head GEMV [" << V << "x" << H << "]"
                      << " CosSim=" << cos_sim << " MaxErr=" << max_err
                      << std::setprecision(3) << " Time=" << ms << " ms"
                      << " True_GDDR6_BW=" << bw_gbs << " GB/s\n"
                      << "[" << (argmax_ok ? "PASS" : "FAIL") << "] GPU Argmax"
                      << " gpu_id=" << gpu_best_id << " cpu_id=" << cpu_best_id
                      << " max_logit=" << h_logits[cpu_best_id] << "\n";
        }

        std::cout << "\n" << (all_pass ? "[ALL PASS]" : "[SOME FAILED]")
                  << " Step 3.1 verification finished.\n";
        return all_pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }
}