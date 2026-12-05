#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::ostringstream oss__;                                                  \
            oss__ << "CUDA error at " << __FILE__ << ":" << __LINE__ << " ("           \
                  << cudaGetErrorName(err__) << "): " << cudaGetErrorString(err__);    \
            throw std::runtime_error(oss__.str());                                     \
        }                                                                              \
    } while (0)

namespace vlm {

class CudaStream {
public:
    explicit CudaStream(unsigned int flags = cudaStreamNonBlocking) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, flags));
    }

    ~CudaStream() {
        if (stream_ != nullptr) {
            cudaStreamDestroy(stream_);
        }
    }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    CudaStream(CudaStream&& other) noexcept : stream_(other.stream_) {
        other.stream_ = nullptr;
    }

    CudaStream& operator=(CudaStream&& other) noexcept {
        if (this != &other) {
            if (stream_ != nullptr) {
                cudaStreamDestroy(stream_);
            }
            stream_ = other.stream_;
            other.stream_ = nullptr;
        }
        return *this;
    }

    cudaStream_t get() const noexcept { return stream_; }

    void synchronize() const { CUDA_CHECK(cudaStreamSynchronize(stream_)); }

private:
    cudaStream_t stream_ = nullptr;
};

class CudaEvent {
public:
    explicit CudaEvent(unsigned int flags = cudaEventDefault) {
        CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags));
    }

    ~CudaEvent() {
        if (event_ != nullptr) {
            cudaEventDestroy(event_);
        }
    }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    CudaEvent(CudaEvent&& other) noexcept : event_(other.event_) {
        other.event_ = nullptr;
    }

    CudaEvent& operator=(CudaEvent&& other) noexcept {
        if (this != &other) {
            if (event_ != nullptr) {
                cudaEventDestroy(event_);
            }
            event_ = other.event_;
            other.event_ = nullptr;
        }
        return *this;
    }

    void record(cudaStream_t stream = nullptr) const {
        CUDA_CHECK(cudaEventRecord(event_, stream));
    }

    void synchronize() const { CUDA_CHECK(cudaEventSynchronize(event_)); }

    static float elapsed_ms(const CudaEvent& start, const CudaEvent& end) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start.event_, end.event_));
        return ms;
    }

    cudaEvent_t get() const noexcept { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(size_t count) { resize(count); }

    ~DeviceBuffer() { release(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    void resize(size_t count) {
        if (count == count_) {
            return;
        }
        release();
        if (count > 0) {
            CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T)));
            count_ = count;
        }
    }

    void copy_from_host(const T* host_src, size_t count) {
        if (count > count_) {
            throw std::out_of_range("DeviceBuffer::copy_from_host exceeds buffer size");
        }
        CUDA_CHECK(cudaMemcpy(ptr_, host_src, count * sizeof(T), cudaMemcpyHostToDevice));
    }

    void copy_to_host(T* host_dst, size_t count) const {
        if (count > count_) {
            throw std::out_of_range("DeviceBuffer::copy_to_host exceeds buffer size");
        }
        CUDA_CHECK(cudaMemcpy(host_dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    void copy_from_host_async(const T* host_src, size_t count, cudaStream_t stream) {
        if (count > count_) {
            throw std::out_of_range("DeviceBuffer::copy_from_host_async exceeds buffer size");
        }
        CUDA_CHECK(cudaMemcpyAsync(ptr_, host_src, count * sizeof(T),
                                   cudaMemcpyHostToDevice, stream));
    }

    void copy_to_host_async(T* host_dst, size_t count, cudaStream_t stream) const {
        if (count > count_) {
            throw std::out_of_range("DeviceBuffer::copy_to_host_async exceeds buffer size");
        }
        CUDA_CHECK(cudaMemcpyAsync(host_dst, ptr_, count * sizeof(T),
                                   cudaMemcpyDeviceToHost, stream));
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return count_; }
    size_t bytes() const noexcept { return count_ * sizeof(T); }

private:
    void release() noexcept {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    T* ptr_ = nullptr;
    size_t count_ = 0;
};

}  // namespace vlm