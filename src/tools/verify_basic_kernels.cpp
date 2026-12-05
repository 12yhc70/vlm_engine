#include "vlm/core/cuda_utils.hpp"
#include "vlm/kernels/elementwise_kernels.cuh"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

struct Metrics {
    double cos_sim = 0.0;
    double max_abs_err = 0.0;
};

Metrics compare_fp16_vs_ref(const std::vector<half>& gpu_out, const std::vector<double>& ref) {
    double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = static_cast<double>(__half2float(gpu_out[i]));
        const double r = ref[i];
        dot += g * r;
        na += g * g;
        nb += r * r;
        max_err = std::max(max_err, std::abs(g - r));
    }
    return {dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12), max_err};
}

}  // namespace

int main() {
    try {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

        constexpr int kTokens = 256;
        constexpr int kHidden = 2048;
        constexpr int kInter = 11008;
        constexpr int kQHeads = 16;
        constexpr int kKVHeads = 2;
        constexpr int kHeadDim = 128;
        constexpr float kEps = 1e-6f;
        constexpr float kTheta = 1000000.0f;

        vlm::CudaStream stream;
        vlm::CudaEvent t0, t1;
        bool all_pass = true;

        auto report = [&](const std::string& name, const Metrics& m, float ms, double bytes_rw) {
            const double bw_gbs = (bytes_rw / 1e9) / (ms / 1e3);
            const bool ok = (m.cos_sim >= 0.9999 && m.max_abs_err < 2e-2);
            all_pass = all_pass && ok;
            std::cout << std::fixed << std::setprecision(6)
                      << "[" << (ok ? "PASS" : "FAIL") << "] " << std::left << std::setw(22) << name
                      << " CosSim=" << m.cos_sim
                      << " MaxErr=" << m.max_abs_err
                      << std::setprecision(3)
                      << " Time=" << ms << " ms"
                      << " BW=" << bw_gbs << " GB/s\n";
        };

        // 1. RMSNorm + Fused Add RMSNorm
        {
            std::vector<half> h_x(kTokens * kHidden), h_res(kTokens * kHidden), h_w(kHidden);
            for (auto& v : h_x) v = __float2half(dist(rng));
            for (auto& v : h_res) v = __float2half(dist(rng));
            for (auto& v : h_w) v = __float2half(0.5f + 0.5f * std::abs(dist(rng)));

            std::vector<double> ref_norm(kTokens * kHidden), ref_fused(kTokens * kHidden);
            for (int t = 0; t < kTokens; ++t) {
                double sq1 = 0.0, sq2 = 0.0;
                for (int c = 0; c < kHidden; ++c) {
                    const double xv = __half2float(h_x[t * kHidden + c]);
                    const double rv = __half2float(h_res[t * kHidden + c]) + xv;
                    sq1 += xv * xv;
                    sq2 += rv * rv;
                }
                const double ir1 = 1.0 / std::sqrt(sq1 / kHidden + kEps);
                const double ir2 = 1.0 / std::sqrt(sq2 / kHidden + kEps);
                for (int c = 0; c < kHidden; ++c) {
                    const double xv = __half2float(h_x[t * kHidden + c]);
                    const double rv = __half2float(h_res[t * kHidden + c]) + xv;
                    const double wv = __half2float(h_w[c]);
                    ref_norm[t * kHidden + c] = xv * ir1 * wv;
                    ref_fused[t * kHidden + c] = rv * ir2 * wv;
                }
            }

            vlm::DeviceBuffer<half> d_x(h_x.size()), d_res(h_res.size()), d_w(h_w.size()), d_y(h_x.size());
            d_x.copy_from_host(h_x.data(), h_x.size());
            d_w.copy_from_host(h_w.data(), h_w.size());

            // Standalone RMSNorm
            vlm::kernels::launch_rmsnorm_fp16(d_x.data(), d_w.data(), d_y.data(), kTokens, kHidden, kEps, stream.get());
            stream.synchronize();
            std::vector<half> h_y(h_x.size());
            d_y.copy_to_host(h_y.data(), h_y.size());

            t0.record(stream.get());
            for (int it = 0; it < 200; ++it) {
                vlm::kernels::launch_rmsnorm_fp16(d_x.data(), d_w.data(), d_y.data(), kTokens, kHidden, kEps, stream.get());
            }
            t1.record(stream.get());
            t1.synchronize();
            report("RMSNorm", compare_fp16_vs_ref(h_y, ref_norm),
                   vlm::CudaEvent::elapsed_ms(t0, t1) / 200.0f,
                   2.0 * h_x.size() * sizeof(half) + h_w.size() * sizeof(half));

            // Fused Add + RMSNorm
            d_res.copy_from_host(h_res.data(), h_res.size());
            vlm::kernels::launch_fused_add_rmsnorm_fp16(
                d_res.data(), d_x.data(), d_w.data(), d_y.data(), kTokens, kHidden, kEps, stream.get());
            stream.synchronize();
            d_y.copy_to_host(h_y.data(), h_y.size());

            t0.record(stream.get());
            for (int it = 0; it < 200; ++it) {
                vlm::kernels::launch_fused_add_rmsnorm_fp16(
                    d_res.data(), d_x.data(), d_w.data(), d_y.data(), kTokens, kHidden, kEps, stream.get());
            }
            t1.record(stream.get());
            t1.synchronize();
            report("FusedAddRMSNorm", compare_fp16_vs_ref(h_y, ref_fused),
                   vlm::CudaEvent::elapsed_ms(t0, t1) / 200.0f,
                   4.0 * h_x.size() * sizeof(half) + h_w.size() * sizeof(half));
        }

        // 2. SwiGLU
        {
            const int64_t total = static_cast<int64_t>(kTokens) * kInter;
            std::vector<half> h_g(total), h_u(total), h_o(total);
            std::vector<double> ref(total);
            for (int64_t i = 0; i < total; ++i) {
                h_g[i] = __float2half(dist(rng));
                h_u[i] = __float2half(dist(rng));
                const double g = __half2float(h_g[i]);
                const double u = __half2float(h_u[i]);
                ref[i] = (g / (1.0 + std::exp(-g))) * u;
            }
            vlm::DeviceBuffer<half> d_g(total), d_u(total), d_o(total);
            d_g.copy_from_host(h_g.data(), total);
            d_u.copy_from_host(h_u.data(), total);

            vlm::kernels::launch_swiglu_fp16(d_g.data(), d_u.data(), d_o.data(), total, stream.get());
            stream.synchronize();
            d_o.copy_to_host(h_o.data(), total);

            t0.record(stream.get());
            for (int it = 0; it < 200; ++it) {
                vlm::kernels::launch_swiglu_fp16(d_g.data(), d_u.data(), d_o.data(), total, stream.get());
            }
            t1.record(stream.get());
            t1.synchronize();
            report("SwiGLU", compare_fp16_vs_ref(h_o, ref),
                   vlm::CudaEvent::elapsed_ms(t0, t1) / 200.0f,
                   3.0 * total * sizeof(half));
        }

        // 3. 3D M-RoPE (section = [16, 24, 24])
        {
            const size_t q_cnt = static_cast<size_t>(kTokens) * kQHeads * kHeadDim;
            const size_t k_cnt = static_cast<size_t>(kTokens) * kKVHeads * kHeadDim;
            std::vector<half> h_q(q_cnt), h_k(k_cnt);
            for (auto& v : h_q) v = __float2half(dist(rng));
            for (auto& v : h_k) v = __float2half(dist(rng));

            // 16x16 image grid: T=1, H=0..15, W=0..15
            std::vector<int32_t> h_pos(3 * kTokens);
            for (int t = 0; t < kTokens; ++t) {
                h_pos[t] = 1;
                h_pos[kTokens + t] = t / 16;
                h_pos[2 * kTokens + t] = t % 16;
            }

            std::vector<double> ref_q(q_cnt), ref_k(k_cnt);
            auto apply_ref = [&](const std::vector<half>& src, std::vector<double>& dst, int heads) {
                const int half_d = kHeadDim / 2;
                for (int t = 0; t < kTokens; ++t) {
                    for (int h = 0; h < heads; ++h) {
                        const size_t off = (static_cast<size_t>(t) * heads + h) * kHeadDim;
                        for (int d = 0; d < half_d; ++d) {
                            const int32_t pos = (d < 16) ? h_pos[t]
                                              : (d < 40) ? h_pos[kTokens + t]
                                                         : h_pos[2 * kTokens + t];
                            const double inv_f = std::pow(static_cast<double>(kTheta), -2.0 * d / kHeadDim);
                            const double ang = pos * inv_f;
                            const double c = std::cos(ang), s = std::sin(ang);
                            const double x0 = __half2float(src[off + d]);
                            const double x1 = __half2float(src[off + d + half_d]);
                            dst[off + d] = x0 * c - x1 * s;
                            dst[off + d + half_d] = x1 * c + x0 * s;
                        }
                    }
                }
            };
            apply_ref(h_q, ref_q, kQHeads);
            apply_ref(h_k, ref_k, kKVHeads);

            vlm::DeviceBuffer<half> d_q(q_cnt), d_k(k_cnt);
            vlm::DeviceBuffer<int32_t> d_pos(h_pos.size());
            d_q.copy_from_host(h_q.data(), q_cnt);
            d_k.copy_from_host(h_k.data(), k_cnt);
            d_pos.copy_from_host(h_pos.data(), h_pos.size());

            vlm::kernels::launch_mrope_fp16(
                d_q.data(), d_k.data(), d_pos.data(),
                kTokens, kQHeads, kKVHeads, kHeadDim, kTheta, 16, 24, 24, stream.get());
            stream.synchronize();

            std::vector<half> out_q(q_cnt), out_k(k_cnt);
            d_q.copy_to_host(out_q.data(), q_cnt);
            d_k.copy_to_host(out_k.data(), k_cnt);

            t0.record(stream.get());
            for (int it = 0; it < 200; ++it) {
                vlm::kernels::launch_mrope_fp16(
                    d_q.data(), d_k.data(), d_pos.data(),
                    kTokens, kQHeads, kKVHeads, kHeadDim, kTheta, 16, 24, 24, stream.get());
            }
            t1.record(stream.get());
            t1.synchronize();
            const float ms = vlm::CudaEvent::elapsed_ms(t0, t1) / 200.0f;
            report("M-RoPE (Q)", compare_fp16_vs_ref(out_q, ref_q), ms,
                   2.0 * (q_cnt + k_cnt) * sizeof(half));
            report("M-RoPE (K)", compare_fp16_vs_ref(out_k, ref_k), ms,
                   2.0 * (q_cnt + k_cnt) * sizeof(half));
        }

        std::cout << "\n" << (all_pass ? "[ALL PASS]" : "[SOME FAILED]")
                  << " Step 2.2 basic CUDA kernels verification finished.\n";
        return all_pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }
}