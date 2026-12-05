#include "vlm/vision/trt_vit_runner.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace vlm {

namespace {

const char* severity_to_str(nvinfer1::ILogger::Severity s) noexcept {
    switch (s) {
        case nvinfer1::ILogger::Severity::kINTERNAL_ERROR: return "INTERNAL_ERROR";
        case nvinfer1::ILogger::Severity::kERROR:          return "ERROR";
        case nvinfer1::ILogger::Severity::kWARNING:        return "WARNING";
        case nvinfer1::ILogger::Severity::kINFO:           return "INFO";
        case nvinfer1::ILogger::Severity::kVERBOSE:        return "VERBOSE";
        default:                                           return "UNKNOWN";
    }
}

std::string shape_to_str(const std::vector<int64_t>& shape) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << shape[i];
    }
    oss << "]";
    return oss.str();
}

size_t compute_elements(const nvinfer1::Dims& dims, std::vector<int64_t>& out_shape) {
    out_shape.clear();
    out_shape.reserve(static_cast<size_t>(dims.nbDims));
    size_t total = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] <= 0) {
            throw std::runtime_error("Expected static positive tensor dimensions in ViT engine");
        }
        out_shape.push_back(dims.d[i]);
        total *= static_cast<size_t>(dims.d[i]);
    }
    return total;
}

}  // namespace

void TrtLogger::log(Severity severity, const char* msg) noexcept {
    if (severity <= min_severity_) {
        std::cerr << "[TRT " << severity_to_str(severity) << "] " << msg << "\n";
    }
}

TrtVitRunner::TrtVitRunner(const std::string& engine_path,
                           nvinfer1::ILogger::Severity log_level)
    : logger_(std::make_unique<TrtLogger>(log_level)) {
    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open TensorRT engine file: " + engine_path);
    }

    const std::streamsize size = file.tellg();
    if (size <= 0) {
        throw std::runtime_error("TensorRT engine file is empty: " + engine_path);
    }
    file.seekg(0, std::ios::beg);

    std::vector<char> engine_blob(static_cast<size_t>(size));
    if (!file.read(engine_blob.data(), size)) {
        throw std::runtime_error("Failed to read TensorRT engine bytes: " + engine_path);
    }

    runtime_.reset(nvinfer1::createInferRuntime(*logger_));
    if (!runtime_) {
        throw std::runtime_error("createInferRuntime failed");
    }

    engine_.reset(runtime_->deserializeCudaEngine(engine_blob.data(), engine_blob.size()));
    if (!engine_) {
        throw std::runtime_error("deserializeCudaEngine failed for: " + engine_path);
    }

    context_.reset(engine_->createExecutionContext());
    if (!context_) {
        throw std::runtime_error("createExecutionContext failed");
    }

    const int32_t nb_io = engine_->getNbIOTensors();
    for (int32_t i = 0; i < nb_io; ++i) {
        const char* name = engine_->getIOTensorName(i);
        const auto mode = engine_->getTensorIOMode(name);
        const auto dtype = engine_->getTensorDataType(name);
        const auto dims = engine_->getTensorShape(name);

        if (dtype != nvinfer1::DataType::kFLOAT) {
            throw std::runtime_error(std::string("Expected FP32 I/O tensor for ") + name);
        }

        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            input_name_ = name;
            input_elements_ = compute_elements(dims, input_shape_);
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
            output_name_ = name;
            output_elements_ = compute_elements(dims, output_shape_);
        }
    }

    if (input_name_.empty() || output_name_.empty()) {
        throw std::runtime_error("Engine must define both input and output tensors");
    }

    std::cout << "[TrtVitRunner] Loaded engine: " << engine_path << "\n"
              << "  - Input  \"" << input_name_ << "\" shape=" << shape_to_str(input_shape_)
              << " (" << input_elements_ << " fp32)\n"
              << "  - Output \"" << output_name_ << "\" shape=" << shape_to_str(output_shape_)
              << " (" << output_elements_ << " fp32)\n";
}

void TrtVitRunner::infer_async(const float* d_pixel_values,
                               float* d_vit_embeds,
                               cudaStream_t stream) {
    if (!context_->setTensorAddress(input_name_.c_str(), const_cast<float*>(d_pixel_values))) {
        throw std::runtime_error("setTensorAddress failed for input: " + input_name_);
    }
    if (!context_->setTensorAddress(output_name_.c_str(), d_vit_embeds)) {
        throw std::runtime_error("setTensorAddress failed for output: " + output_name_);
    }
    if (!context_->enqueueV3(stream)) {
        throw std::runtime_error("TensorRT enqueueV3 failed");
    }
}

}  // namespace vlm