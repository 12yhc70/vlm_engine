#include "vlm/core/cuda_utils.hpp"
#include "vlm/kernels/attention_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

void test_seq_len(int seq_len, vlm::CudaStream& stream, bool& all_pass) {
    constexpr int kQHeads = 16;
    constexpr int kKVHeads = 2;
    constexpr int kHeadDim = 128;
    constexpr int kMaxSeq = 2048;

    std::mt19937 rng(42 + seq_len);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 构造随机 Q [16, 128] 与历史 K/V [seq_len, 2, 128]
    std::vector<half> h_q(kQHeads * kHeadDim);
    std::vector<half> h_k_all(static_cast<size_t>(seq_len) * kKVHeads * kHeadDim);
    std::vector<half> h_v_all(static_cast<size_t>(seq_len) * kKVHeads * kHeadDim);
    for (auto& v : h_q) v = __float2half(dist(rng));
    for (auto& v : h_k_all) v = __float2half(dist(rng));
    for (auto& v : h_v_all) v = __float2half(dist(rng));

    // GPU 缓冲区（全部在同一条 stream 上异步拷贝，彻底避免跨流竞争）
    vlm::DeviceBuffer<half> d_q(h_q.size()), d_out(h_q.size());
    vlm::DeviceBuffer<half> d_k_new(h_k_all.size()), d_v_new(h_v_all.size());
    vlm::DeviceBuffer<half> d_k_cache(static_cast<size_t>(kKVHeads) * kMaxSeq * kHeadDim);
    vlm::DeviceBuffer<half> d_v_cache(static_cast<size_t>(kKVHeads) * kMaxSeq * kHeadDim);

    d_q.copy_from_host_async(h_q.data(), h_q.size(), stream.get());
    d_k_new.copy_from_host_async(h_k_all.data(), h_k_all.size(), stream.get());
    d_v_new.copy_from_host_async(h_v_all.data(), h_v_all.size(), stream.get());

    // 1. 先测试 KV Cache 写入（把前 seq_len-1 批量写入，再单独追加最后 1 个 token）
    if (seq_len > 1) {
        vlm::kernels::launch_kv_cache_append_fp16(
            d_k_new.data(), d_v_new.data(), d_k_cache.data(), d_v_cache.data(),
            seq_len - 1, kKVHeads, kHeadDim, kMaxSeq, 0, stream.get());
    }
    const size_t last_off = static_cast<size_t>(seq_len - 1) * kKVHeads * kHeadDim;
    vlm::kernels::launch_kv_cache_append_fp16(
        d_k_new.data() + last_off, d_v_new.data() + last_off,
        d_k_cache.data(), d_v_cache.data(),
        1, kKVHeads, kHeadDim, kMaxSeq, seq_len - 1, stream.get());

    // 2. 跑 GQA Decode Attention（Online Softmax）
    vlm::kernels::launch_gqa_decode_attention_fp16(
        d_q.data(), d_k_cache.data(), d_v_cache.data(), d_out.data(),
        kQHeads, kKVHeads, kHeadDim, kMaxSeq, seq_len, stream.get());
    stream.synchronize();

    std::vector<half> h_out(h_q.size());
    d_out.copy_to_host(h_out.data(), h_out.size());

    // 3. CPU FP64 标准两遍 Safe Softmax 参考答案
    const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
    const int gqa_ratio = kQHeads / kKVHeads;
    double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;

    for (int qh = 0; qh < kQHeads; ++qh) {
        const int kvh = qh / gqa_ratio;
        std::vector<double> scores(seq_len);
        double max_s = -1e300;
        for (int t = 0; t < seq_len; ++t) {
            double s = 0.0;
            const size_t k_off = (static_cast<size_t>(t) * kKVHeads + kvh) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) {
                s += static_cast<double>(__half2float(h_q[qh * kHeadDim + d])) *
                     static_cast<double>(__half2float(h_k_all[k_off + d]));
            }
            scores[t] = s * scale;
            max_s = std::max(max_s, scores[t]);
        }
        double sum_exp = 0.0;
        for (int t = 0; t < seq_len; ++t) {
            scores[t] = std::exp(scores[t] - max_s);
            sum_exp += scores[t];
        }
        for (int d = 0; d < kHeadDim; ++d) {
            double ref = 0.0;
            for (int t = 0; t < seq_len; ++t) {
                const size_t v_off = (static_cast<size_t>(t) * kKVHeads + kvh) * kHeadDim;
                ref += (scores[t] / sum_exp) * static_cast<double>(__half2float(h_v_all[v_off + d]));
            }
            const double g = static_cast<double>(__half2float(h_out[qh * kHeadDim + d]));
            dot += g * ref;
            na += g * g;
            nb += ref * ref;
            max_err = std::max(max_err, std::abs(g - ref));
        }
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);

    // 4. 延迟压测（200 次）
    vlm::CudaEvent t0, t1;
    t0.record(stream.get());
    constexpr int kIters = 200;
    for (int it = 0; it < kIters; ++it) {
        vlm::kernels::launch_gqa_decode_attention_fp16(
            d_q.data(), d_k_cache.data(), d_v_cache.data(), d_out.data(),
            kQHeads, kKVHeads, kHeadDim, kMaxSeq, seq_len, stream.get());
    }
    t1.record(stream.get());
    t1.synchronize();
    const float ms = vlm::CudaEvent::elapsed_ms(t0, t1) / kIters;

    const bool ok = (cos_sim >= 0.9999 && max_err < 1e-2);
    all_pass = all_pass && ok;
    std::cout << std::fixed << std::setprecision(6)
              << "[" << (ok ? "PASS" : "FAIL") << "] GQA Decode Attention (seq_len="
              << std::setw(4) << seq_len << ")"
              << " CosSim=" << cos_sim
              << " MaxErr=" << max_err
              << std::setprecision(3)
              << " Time=" << ms << " ms\n";
}

}  // namespace

int main() {
    try {
        vlm::CudaStream stream;
        bool all_pass = true;
        std::cout << "=== Step 2.4 KV Cache + GQA Decode Attention Verification ===\n";
        test_seq_len(64, stream, all_pass);
        test_seq_len(512, stream, all_pass);
        test_seq_len(2048, stream, all_pass);
        std::cout << "\n" << (all_pass ? "[ALL PASS]" : "[SOME FAILED]")
                  << " Step 2.4 verification finished.\n";
        return all_pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }
}