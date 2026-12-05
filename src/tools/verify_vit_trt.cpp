#include "vlm/core/cuda_utils.hpp"
#include "vlm/vision/trt_vit_runner.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<float> load_bin_f32(const std::string& path, size_t expected_elements) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open binary file: " + path);
    }
    const std::streamsize bytes = file.tellg();
    const size_t expected_bytes = expected_elements * sizeof(float);
    if (static_cast<size_t>(bytes) != expected_bytes) {
        throw std::runtime_error("Binary size mismatch for " + path +
                                 ": got " + std::to_string(bytes) +
                                 " bytes, expected " + std::to_string(expected_bytes));
    }
    file.seekg(0, std::ios::beg);
    std::vector<float> buf(expected_elements);
    if (!file.read(reinterpret_cast<char*>(buf.data()), bytes)) {
        throw std::runtime_error("Failed to read binary file: " + path);
    }
    return buf;
}

struct AccuracyMetrics {
    double cos_sim = 0.0;
    double max_abs_err = 0.0;
    double mae = 0.0;
    double rmse = 0.0;
};

AccuracyMetrics compute_accuracy(const std::vector<float>& pred,
                                 const std::vector<float>& ref) {
    double dot = 0.0;
    double norm_p = 0.0;
    double norm_r = 0.0;
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    double max_abs = 0.0;

    for (size_t i = 0; i < pred.size(); ++i) {
        const double p = static_cast<double>(pred[i]);
        const double r = static_cast<double>(ref[i]);
        const double diff = std::abs(p - r);
        dot += p * r;
        norm_p += p * p;
        norm_r += r * r;
        sum_abs += diff;
        sum_sq += diff * diff;
        if (diff > max_abs) max_abs = diff;
    }

    AccuracyMetrics m;
    m.cos_sim = dot / (std::sqrt(norm_p) * std::sqrt(norm_r) + 1e-12);
    m.max_abs_err = max_abs;
    m.mae = sum_abs / static_cast<double>(pred.size());
    m.rmse = std::sqrt(sum_sq / static_cast<double>(pred.size()));
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string engine_path =
            (argc > 1) ? argv[1] : "D:/vlm_engine/artifacts/vit_448_fp16.engine";
        const std::string golden_dir =
            (argc > 2) ? argv[2] : "D:/vlm_engine/artifacts/golden";
        const int warmup_iters = 10;
        const int bench_iters = (argc > 3) ? std::stoi(argv[3]) : 50;

        vlm::TrtVitRunner runner(engine_path);
        vlm::CudaStream stream;

        const auto h_input =
            load_bin_f32(golden_dir + "/vit_pixel_values.bin", runner.input_elements());
        const auto h_ref =
            load_bin_f32(golden_dir + "/vit_embeds_ref.bin", runner.output_elements());

        vlm::DeviceBuffer<float> d_input(runner.input_elements());
        vlm::DeviceBuffer<float> d_output(runner.output_elements());
        d_input.copy_from_host(h_input.data(), h_input.size());

        // 1. 精度对齐校验
        runner.infer_async(d_input.data(), d_output.data(), stream.get());
        stream.synchronize();

        std::vector<float> h_output(runner.output_elements());
        d_output.copy_to_host(h_output.data(), h_output.size());

        const auto metrics = compute_accuracy(h_output, h_ref);
        std::cout << std::fixed << std::setprecision(6)
                  << "\n=== Accuracy vs PyTorch Golden (FP16) ===\n"
                  << "  CosSim    : " << metrics.cos_sim << "\n"
                  << "  MAE       : " << metrics.mae << "\n"
                  << "  RMSE      : " << metrics.rmse << "\n"
                  << "  MaxAbsErr : " << metrics.max_abs_err << "\n";

        std::cout << "  First 6 values (TRT vs Ref): ";
        for (int i = 0; i < 6; ++i) {
            std::cout << "(" << std::setprecision(4) << h_output[i]
                      << " / " << h_ref[i] << ") ";
        }
        std::cout << "\n";

        // 2. GPU 纯计算延迟基准测试（CUDA Event 计时）
        for (int i = 0; i < warmup_iters; ++i) {
            runner.infer_async(d_input.data(), d_output.data(), stream.get());
        }
        stream.synchronize();

        std::vector<float> latencies_ms;
        latencies_ms.reserve(static_cast<size_t>(bench_iters));
        vlm::CudaEvent ev_start;
        vlm::CudaEvent ev_end;

        for (int i = 0; i < bench_iters; ++i) {
            ev_start.record(stream.get());
            runner.infer_async(d_input.data(), d_output.data(), stream.get());
            ev_end.record(stream.get());
            ev_end.synchronize();
            latencies_ms.push_back(vlm::CudaEvent::elapsed_ms(ev_start, ev_end));
        }

        std::sort(latencies_ms.begin(), latencies_ms.end());
        const float sum_ms = std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0f);
        const float mean_ms = sum_ms / static_cast<float>(latencies_ms.size());
        const float p50_ms = latencies_ms[latencies_ms.size() / 2];
        const float p95_ms = latencies_ms[static_cast<size_t>(latencies_ms.size() * 0.95)];

        std::cout << std::fixed << std::setprecision(3)
                  << "\n=== GPU Latency Benchmark (" << bench_iters << " iters) ===\n"
                  << "  Mean : " << mean_ms << " ms (" << (1000.0f / mean_ms) << " FPS)\n"
                  << "  Min  : " << latencies_ms.front() << " ms\n"
                  << "  P50  : " << p50_ms << " ms\n"
                  << "  P95  : " << p95_ms << " ms\n"
                  << "  Max  : " << latencies_ms.back() << " ms\n";

        if (metrics.cos_sim < 0.999) {
            std::cerr << "\n[FAIL] CosSim below 0.999 threshold!\n";
            return 1;
        }
        std::cout << "\n[PASS] TensorRT 10 ViT C++ verification succeeded.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}