#include "vlm/core/cuda_utils.hpp"
#include "vlm/kernels/elementwise_kernels.cuh"
#include "vlm/kernels/lm_head_kernels.cuh"
#include "vlm/llm/qwen25_vl_llm_runner.hpp"
#include "vlm/vision/trt_vit_runner.hpp"

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<float> load_fp32_bin(const std::string& path, size_t expected_elems) {
    std::ifstream fin(path, std::ios::binary | std::ios::ate);
    if (!fin) {
        throw std::runtime_error("无法打开像素特征文件: " + path);
    }
    const size_t bytes = static_cast<size_t>(fin.tellg());
    if (bytes != expected_elems * sizeof(float)) {
        throw std::runtime_error("像素特征文件大小与 ViT 输入不匹配: " + path);
    }
    std::vector<float> buf(expected_elems);
    fin.seekg(0, std::ios::beg);
    fin.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(bytes));
    return buf;
}

}  // 匿名命名空间结束

int main(int argc, char** argv) {
    const std::string vit_engine =
        (argc > 1) ? argv[1] : R"(D:\vlm_engine\artifacts\vit_448_fp16_safe.engine)";
    const std::string llm_weights =
        (argc > 2) ? argv[2] : R"(D:\vlm_engine\artifacts\qwen2_5_vl_3b_llm_w4a16_g128.bin)";
    const std::string pixel_bin =
        (argc > 3) ? argv[3] : R"(D:\vlm_engine\artifacts\golden\vit_pixel_values.bin)";
    const int max_new_tokens = (argc > 4) ? std::stoi(argv[4]) : 64;
    const std::string custom_suffix_csv = (argc > 5) ? argv[5] : "";

    try {
        std::cout << "=== Step 5.1 Batched Prefill (Tensor Core GEMM) Qwen2.5-VL-3B ===\n";

        // 1. 加载视觉引擎（TensorRT 10）与语言引擎（W4A16 CUDA + cuBLAS Prefill）
        vlm::TrtVitRunner vit(vit_engine);
        vlm::Qwen25VLLlmRunner llm(llm_weights, 2048);

        // 2. 加载预处理好的 448x448 图像 patch 数据 [1024, 1176] FP32
        const auto h_pixels = load_fp32_bin(pixel_bin, vit.input_elements());
        vlm::DeviceBuffer<float> d_pixels(vit.input_elements());
        vlm::DeviceBuffer<float> d_vit_fp32(vit.output_elements());  // [256, 2048] FP32

        // "<|im_start|>user\n<|vision_start|>"
        const std::vector<int32_t> prefix_ids = {151644, 872, 198, 151652};
        // 默认后缀："<|vision_end|>Describe this image briefly.<|im_end|>\n<|im_start|>assistant\n"
        // 若通过 argv[5] 传入逗号分隔的 token IDs，则支持任意中英文自定义提问！
        std::vector<int32_t> suffix_ids = {
            151653, 74785, 419, 2168, 26753, 13, 151645, 198, 151644, 77091, 198
        };
        if (!custom_suffix_csv.empty()) {
            suffix_ids.clear();
            size_t start = 0;
            while (start < custom_suffix_csv.size()) {
                const size_t comma = custom_suffix_csv.find(',', start);
                const std::string tok = (comma == std::string::npos)
                    ? custom_suffix_csv.substr(start)
                    : custom_suffix_csv.substr(start, comma - start);
                if (!tok.empty()) {
                    suffix_ids.push_back(std::stoi(tok));
                }
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        }

        constexpr int kGridH = 16;
        constexpr int kGridW = 16;
        constexpr int kImgTokens = kGridH * kGridW;  // 256
        constexpr int kHidden = 2048;
        const int total_prefill = static_cast<int>(prefix_ids.size()) + kImgTokens + static_cast<int>(suffix_ids.size());

        // 预构造 [3, total_prefill] 的 3D M-RoPE 坐标矩阵
        std::vector<int32_t> h_pos_ids(3 * total_prefill);
        int tok_idx = 0;
        int32_t pos_base = 0;
        for (size_t i = 0; i < prefix_ids.size(); ++i) {
            h_pos_ids[tok_idx] = pos_base;
            h_pos_ids[total_prefill + tok_idx] = pos_base;
            h_pos_ids[2 * total_prefill + tok_idx] = pos_base;
            ++tok_idx;
            ++pos_base;
        }
        for (int r = 0; r < kGridH; ++r) {
            for (int c = 0; c < kGridW; ++c) {
                h_pos_ids[tok_idx] = pos_base;
                h_pos_ids[total_prefill + tok_idx] = pos_base + r;
                h_pos_ids[2 * total_prefill + tok_idx] = pos_base + c;
                ++tok_idx;
            }
        }
        pos_base += kGridH;  // 图像后文本坐标从 4 + max(1, 16, 16) = 20 继续
        for (size_t i = 0; i < suffix_ids.size(); ++i) {
            h_pos_ids[tok_idx] = pos_base;
            h_pos_ids[total_prefill + tok_idx] = pos_base;
            h_pos_ids[2 * total_prefill + tok_idx] = pos_base;
            ++tok_idx;
            ++pos_base;
        }
        const int32_t decode_start_pos = pos_base;

        // GPU 端拼装完整多模态输入序列 [271, 2048] FP16（零主机特征拷贝）
        vlm::DeviceBuffer<int32_t> d_prefix_ids(prefix_ids.size());
        vlm::DeviceBuffer<int32_t> d_suffix_ids(suffix_ids.size());
        vlm::DeviceBuffer<half> d_prefill_embeds(static_cast<size_t>(total_prefill) * kHidden);

        cudaStream_t stream = llm.stream();
        d_pixels.copy_from_host_async(h_pixels.data(), h_pixels.size(), stream);
        d_prefix_ids.copy_from_host_async(prefix_ids.data(), prefix_ids.size(), stream);
        d_suffix_ids.copy_from_host_async(suffix_ids.data(), suffix_ids.size(), stream);

        auto run_once = [&](bool verbose) {
            llm.reset();

            // 1. TensorRT ViT + GPU 零拷贝拼装 [prefix | 256 visual | suffix]
            const auto t_vit_0 = std::chrono::steady_clock::now();
            vit.infer_async(d_pixels.data(), d_vit_fp32.data(), stream);
            vlm::kernels::launch_embedding_lookup_fp16(
                d_prefix_ids.data(), llm.embed_tokens_ptr(),
                d_prefill_embeds.data(), static_cast<int>(prefix_ids.size()), kHidden, stream);
            vlm::kernels::launch_fp32_to_fp16(
                d_vit_fp32.data(),
                d_prefill_embeds.data() + prefix_ids.size() * kHidden,
                static_cast<int64_t>(vit.output_elements()), stream);
            vlm::kernels::launch_embedding_lookup_fp16(
                d_suffix_ids.data(), llm.embed_tokens_ptr(),
                d_prefill_embeds.data() + (prefix_ids.size() + kImgTokens) * kHidden,
                static_cast<int>(suffix_ids.size()), kHidden, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto t_vit_1 = std::chrono::steady_clock::now();
            const double vit_ms =
                std::chrono::duration<double, std::milli>(t_vit_1 - t_vit_0).count();

            // 2. 一次性 Batched Prefill（36 层 Tensor Core GEMM，权重只读 1 遍！）
            const auto t_prefill_0 = std::chrono::steady_clock::now();
            int32_t next_token = llm.forward_prefill_embeds(
                d_prefill_embeds.data(), h_pos_ids.data(), total_prefill, true);
            const auto t_prefill_1 = std::chrono::steady_clock::now();
            const double prefill_ms =
                std::chrono::duration<double, std::milli>(t_prefill_1 - t_prefill_0).count();

            // 3. 自回归 Decode
            const int32_t eos_id = static_cast<int32_t>(llm.config().eos_token_id);
            std::vector<int32_t> generated;
            generated.push_back(next_token);

            const auto t_dec_0 = std::chrono::steady_clock::now();
            int32_t cur_p = decode_start_pos;
            for (int step = 1; step < max_new_tokens; ++step) {
                if (next_token == eos_id) break;
                next_token = llm.forward_token(next_token, cur_p, cur_p, cur_p, true);
                generated.push_back(next_token);
                ++cur_p;
            }
            const auto t_dec_1 = std::chrono::steady_clock::now();
            const double decode_ms =
                std::chrono::duration<double, std::milli>(t_dec_1 - t_dec_0).count();

            if (verbose) {
                size_t free_mem = 0, total_mem = 0;
                CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
                const double used_gib = static_cast<double>(total_mem - free_mem) / (1024.0 * 1024.0 * 1024.0);
                const double total_gib = static_cast<double>(total_mem) / (1024.0 * 1024.0 * 1024.0);

                const int dec_steps = static_cast<int>(generated.size()) - 1;
                const double tps = (dec_steps > 0 && decode_ms > 0.0)
                    ? (static_cast<double>(dec_steps) / (decode_ms / 1000.0))
                    : 0.0;

                std::cout << std::fixed << std::setprecision(2)
                          << "[VRAM] Total Used          : " << used_gib << " / " << total_gib << " GiB\n"
                          << "ViT Encode (TensorRT 10)   : " << vit_ms << " ms\n"
                          << "LLM Batched Prefill (" << total_prefill << ")  : " << prefill_ms << " ms\n"
                          << "Total TTFT (ViT + Prefill) : " << (vit_ms + prefill_ms) << " ms\n"
                          << "LLM Decode (" << dec_steps << " tokens)     : " << decode_ms << " ms ("
                          << tps << " tokens/s, " << (dec_steps > 0 ? decode_ms / dec_steps : 0.0)
                          << " ms/token)\n";

                std::cout << "Generated token IDs: [";
                for (size_t i = 0; i < generated.size(); ++i) {
                    if (i > 0) std::cout << ", ";
                    std::cout << generated[i];
                }
                std::cout << "]\n";
            }
        };

        // 1 次预热 + 对比 Eager Decode vs CUDA Graph Decode
        llm.set_use_cuda_graph(false);
        run_once(false);
        std::cout << "\n--- [Mode A] Batched Prefill + Eager Decode ---\n";
        run_once(true);

        llm.set_use_cuda_graph(true);
        run_once(false);  // 首次捕获 CUDA Graph 预热
        std::cout << "\n--- [Mode B] Batched Prefill + CUDA Graph Decode ---\n";
        run_once(true);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }
}
