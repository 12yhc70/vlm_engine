#pragma once

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vlm {

class TrtLogger final : public nvinfer1::ILogger {
public:
    explicit TrtLogger(Severity min_severity = Severity::kWARNING) noexcept
        : min_severity_(min_severity) {}

    void log(Severity severity, const char* msg) noexcept override;

private:
    Severity min_severity_;
};

class TrtVitRunner {
public:
    explicit TrtVitRunner(
        const std::string& engine_path,
        nvinfer1::ILogger::Severity log_level = nvinfer1::ILogger::Severity::kWARNING);

    ~TrtVitRunner() = default;

    TrtVitRunner(const TrtVitRunner&) = delete;
    TrtVitRunner& operator=(const TrtVitRunner&) = delete;
    TrtVitRunner(TrtVitRunner&&) noexcept = default;
    TrtVitRunner& operator=(TrtVitRunner&&) noexcept = default;

    void infer_async(const float* d_pixel_values,
                     float* d_vit_embeds,
                     cudaStream_t stream);

    size_t input_elements() const noexcept { return input_elements_; }
    size_t output_elements() const noexcept { return output_elements_; }
    const std::vector<int64_t>& input_shape() const noexcept { return input_shape_; }
    const std::vector<int64_t>& output_shape() const noexcept { return output_shape_; }
    const std::string& input_name() const noexcept { return input_name_; }
    const std::string& output_name() const noexcept { return output_name_; }

private:
    // 严格保证析构逆序：context_ -> engine_ -> runtime_ -> logger_
    std::unique_ptr<TrtLogger> logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    std::string input_name_;
    std::string output_name_;
    std::vector<int64_t> input_shape_;
    std::vector<int64_t> output_shape_;
    size_t input_elements_ = 0;
    size_t output_elements_ = 0;
};

}  // namespace vlm
