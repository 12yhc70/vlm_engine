#include "vlm/llm/qwen25_vl_llm_runner.hpp"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::string bin_path =
        (argc > 1) ? argv[1] : R"(D:\vlm_engine\artifacts\qwen2_5_vl_3b_llm_w4a16_g128.bin)";
    const int max_new_tokens = (argc > 2) ? std::stoi(argv[2]) : 32;

    try {
        vlm::Qwen25VLLlmRunner runner(bin_path, 2048);
        const int32_t eos_id = static_cast<int32_t>(runner.config().eos_token_id);  // 151645

        // 真实 Qwen2.5-VL 对话模板：
        // "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"
        const std::vector<int32_t> prompt_ids = {
            151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198
        };

        std::cout << "=== Step 3.2 Pure C++/CUDA Qwen2.5-VL-3B LLM Decode Test ===\n";
        std::cout << "Prompt tokens: " << prompt_ids.size() << "\n";

        // 1. Prefill 阶段（纯文本 token，T = H = W = pos）
        const auto t_prefill_start = std::chrono::steady_clock::now();
        int32_t next_token = -1;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            const int32_t p = static_cast<int32_t>(i);
            const bool is_last = (i + 1 == prompt_ids.size());
            next_token = runner.forward_token(prompt_ids[i], p, p, p, is_last);
        }
        const auto t_prefill_end = std::chrono::steady_clock::now();
        const double prefill_ms =
            std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();

        // 2. Decode 自回归生成阶段
        std::vector<int32_t> generated;
        generated.push_back(next_token);

        const auto t_dec_start = std::chrono::steady_clock::now();
        int32_t cur_pos = static_cast<int32_t>(prompt_ids.size());
        for (int step = 1; step < max_new_tokens; ++step) {
            if (next_token == eos_id) break;
            next_token = runner.forward_token(next_token, cur_pos, cur_pos, cur_pos, true);
            generated.push_back(next_token);
            ++cur_pos;
        }
        const auto t_dec_end = std::chrono::steady_clock::now();
        const double decode_ms =
            std::chrono::duration<double, std::milli>(t_dec_end - t_dec_start).count();

        const int dec_steps = static_cast<int>(generated.size()) - 1;
        const double tps = (dec_steps > 0 && decode_ms > 0.0)
            ? (static_cast<double>(dec_steps) / (decode_ms / 1000.0))
            : 0.0;

        std::cout << std::fixed << std::setprecision(2)
                  << "TTFT (Prefill " << prompt_ids.size() << " tokens) : " << prefill_ms << " ms\n"
                  << "Decode (" << dec_steps << " tokens)          : " << decode_ms << " ms ("
                  << tps << " tokens/s, " << (dec_steps > 0 ? decode_ms / dec_steps : 0.0)
                  << " ms/token)\n";

        std::cout << "Generated token IDs: [";
        for (size_t i = 0; i < generated.size(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << generated[i];
        }
        std::cout << "]\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }
}