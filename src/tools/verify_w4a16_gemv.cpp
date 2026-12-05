#include "vlm/core/cuda_utils.hpp"
#include "vlm/core/weight_loader.hpp"
#include "vlm/kernels/w4a16_gemv.cuh"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {
void test_real_layer(
    const vlm::WeightLoader& loader,
    const std::string& prefix,
    vlm::CudaStream& stream,
    bool& all_pass) {
    const auto w = loader.get_w4_linear(prefix);
    const int N = static_cast<int>(w.out_features);
    const int K = static_cast<int>(w.in_features);
    const int G = static_cast<int>(w.group_size);

    // Random FP16 input vector x[K]
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<half> h_x(K);
    for (int k = 0; k < K; ++k) {
        h_x[k] = __float2half(dist(rng));
    }

    vlm::DeviceBuffer<half> d_x(K), d_y(N);
    d_x.copy_from_host_async(h_x.data(), K, stream.get());

    // GPU inference
    const half* d_scales = reinterpret_cast<const half*>(w.scales);
    const half* d_bias = reinterpret_cast<const half*>(w.bias);
    vlm::kernels::launch_w4a16_gemv_fp16(
        d_x.data(), w.qweight, d_scales, d_bias, d_y.data(), N, K, G, stream.get());
    stream.synchronize();

    std::vector<half> h_y(N);
    d_y.copy_to_host(h_y.data(), N);

    // CPU FP64 reference (copy quantized weights back once for exact check)
    std::vector<uint32_t> h_qw(static_cast<size_t>(N) * (K / 8));
    std::vector<half> h_sc(static_cast<size_t>(N) * (K / G));
    std::vector<half> h_b(w.bias ? N : 0);
    CUDA_CHECK(cudaMemcpy(h_qw.data(), w.qweight, h_qw.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sc.data(), d_scales, h_sc.size() * sizeof(half), cudaMemcpyDeviceToHost));
    if (w.bias) {
        CUDA_CHECK(cudaMemcpy(h_b.data(), d_bias, h_b.size() * sizeof(half), cudaMemcpyDeviceToHost));
    }

    double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
    const int k_packs = K / 8;
    const int num_groups = K / G;
    for (int n = 0; n < N; ++n) {
        double ref = w.bias ? static_cast<double>(__half2float(h_b[n])) : 0.0;
        for (int p = 0; p < k_packs; ++p) {
            const uint32_t packed = h_qw[static_cast<size_t>(n) * k_packs + p];
            const int k0 = p * 8;
            const double s = static_cast<double>(__half2float(h_sc[static_cast<size_t>(n) * num_groups + k0 / G]));
            for (int i = 0; i < 8; ++i) {
                const double w_val = (static_cast<double>((packed >> (4 * i)) & 0xFu) - 8.0) * s;
                ref += w_val * static_cast<double>(__half2float(h_x[k0 + i]));
            }
        }
        const double g = static_cast<double>(__half2float(h_y[n]));
        dot += g * ref;
        na += g * g;
        nb += ref * ref;
        max_err = std::max(max_err, std::abs(g - ref));
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);

    // Benchmark (200 iters)
    vlm::CudaEvent t0, t1;
    t0.record(stream.get());
    constexpr int kIters = 200;
    for (int it = 0; it < kIters; ++it) {
        vlm::kernels::launch_w4a16_gemv_fp16(
            d_x.data(), w.qweight, d_scales, d_bias, d_y.data(), N, K, G, stream.get());
    }
    t1.record(stream.get());
    t1.synchronize();
    const float ms = vlm::CudaEvent::elapsed_ms(t0, t1) / kIters;

    // Effective weight + scales + x + y bytes read/written
    const double bytes = static_cast<double>(N) * (K / 2.0)          // INT4 qweight
                       + static_cast<double>(N) * (K / G) * 2.0      // FP16 scales
                       + static_cast<double>(K + N) * 2.0;           // FP16 x + y
    const double bw_gbs = (bytes / 1e9) / (ms / 1e3);

    const bool ok = (cos_sim >= 0.9999 && max_err < 2e-2);
    all_pass = all_pass && ok;
    std::cout << std::fixed << std::setprecision(6)
              << "[" << (ok ? "PASS" : "FAIL") << "] " << std::left << std::setw(34) << prefix
              << " [" << std::setw(5) << N << "x" << std::setw(5) << K << "]"
              << " CosSim=" << cos_sim
              << " MaxErr=" << max_err
              << std::setprecision(3)
              << " Time=" << ms << " ms"
              << " BW=" << bw_gbs << " GB/s\n";
}
}  // namespace

int main(int argc, char** argv) {
    const std::string bin_path =
        (argc > 1) ? argv[1] : R"(D:\vlm_engine\artifacts\qwen2_5_vl_3b_llm_w4a16_g128.bin)";
    try {
        vlm::WeightLoader loader(bin_path);
        vlm::CudaStream stream;
        bool all_pass = true;

        std::cout << "=== W4A16 GEMV V1 Benchmark (Real Qwen2.5-VL-3B Weights) ===\n";
        test_real_layer(loader, "model.layers.0.self_attn.q_proj", stream, all_pass);
        test_real_layer(loader, "model.layers.0.mlp.gate_proj", stream, all_pass);
        test_real_layer(loader, "model.layers.0.mlp.down_proj", stream, all_pass);

        std::cout << "\n" << (all_pass ? "[ALL PASS]" : "[SOME FAILED]")
                  << " Step 2.3 W4A16 GEMV V1 verification finished.\n";
        return all_pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }
}