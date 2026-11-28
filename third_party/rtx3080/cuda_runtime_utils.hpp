#pragma once
// DeviceBuffer and CudaStream from zapabob/rtx3080-cuda135-kernels 13c0771.
// Only the CUDA runtime subset is required. Use Inkling2 diagnostics for errors.
#include "inkling2/logging.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace rtx3080 {
inline void check_cuda(cudaError_t status, const char* expression) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(expression) + ": " + cudaGetErrorString(status));
}
#define RTX3080_CUDA_CHECK(expr) ::rtx3080::check_cuda((expr), #expr)
inline void log_warn(const char* component, const std::string& message) {
    IK_LOG_WARN(component, message);
}
/// Deterministic RAII wrapper for device memory allocations.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(std::size_t count) : count_(count) {
        if (count_ > 0) {
            RTX3080_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), count_ * sizeof(T)));
        }
    }

    ~DeviceBuffer() {
        reset();
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)), count_(std::exchange(other.count_, 0)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            const cudaError_t err = cudaFree(ptr_);
            if (err != cudaSuccess) {
                log_warn("DeviceBuffer", std::string("cudaFree failed: ") + cudaGetErrorString(err));
            }
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    void copy_from_host(const T* src, std::size_t count, cudaStream_t stream = nullptr) {
        if (count > count_) {
            throw std::out_of_range("DeviceBuffer::copy_from_host count exceeds capacity");
        }
        if (stream != nullptr) {
            RTX3080_CUDA_CHECK(cudaMemcpyAsync(ptr_, src, count * sizeof(T), cudaMemcpyHostToDevice, stream));
        } else {
            RTX3080_CUDA_CHECK(cudaMemcpy(ptr_, src, count * sizeof(T), cudaMemcpyHostToDevice));
        }
    }

    void copy_to_host(T* dst, std::size_t count, cudaStream_t stream = nullptr) const {
        if (count > count_) {
            throw std::out_of_range("DeviceBuffer::copy_to_host count exceeds capacity");
        }
        if (stream != nullptr) {
            RTX3080_CUDA_CHECK(cudaMemcpyAsync(dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
        } else {
            RTX3080_CUDA_CHECK(cudaMemcpy(dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }

    void zero_async(cudaStream_t stream = nullptr) {
        if (ptr_ != nullptr && count_ > 0) {
            RTX3080_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, count_ * sizeof(T), stream));
        }
    }

    [[nodiscard]] T* data() noexcept { return ptr_; }
    [[nodiscard]] const T* data() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return count_ * sizeof(T); }

private:
    T* ptr_{nullptr};
    std::size_t count_{0};
};

class CudaStream {
public:
    explicit CudaStream(unsigned int flags = cudaStreamNonBlocking) {
        RTX3080_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, flags));
    }

    ~CudaStream() {
        if (stream_ != nullptr) {
            const cudaError_t err = cudaStreamDestroy(stream_);
            if (err != cudaSuccess) {
                log_warn("CudaStream", std::string("cudaStreamDestroy failed: ") + cudaGetErrorString(err));
            }
        }
    }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

    void synchronize() const {
        RTX3080_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

private:
    cudaStream_t stream_{nullptr};
};

} // namespace rtx3080
