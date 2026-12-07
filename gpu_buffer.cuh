#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace cuda_backend {

inline void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

class GpuBuffer {
public:
    explicit GpuBuffer(std::size_t capacity) : capacity_(capacity) {
        if (capacity_ == 0 || capacity_ > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
            throw std::invalid_argument("Invalid GPU buffer capacity");
        }
        check_cuda(cudaMalloc(&data_, capacity_ * sizeof(float)), "allocate GPU buffer");
    }

    GpuBuffer(const float* source, std::size_t count) : GpuBuffer(count) {
        copy_from_host(source, count);
    }

    ~GpuBuffer() {
        cudaFree(data_);
    }

    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;

    std::size_t capacity() const { return capacity_; }
    float* data() { return data_; }
    const float* data() const { return data_; }

    void copy_from_host(const float* source, std::size_t count) {
        check_cuda(cudaMemcpy(data_, source, checked_bytes(count), cudaMemcpyHostToDevice),
                   "copy GPU buffer from host");
    }

    void copy_to_host(float* target, std::size_t count) const {
        check_cuda(cudaMemcpy(target, data_, checked_bytes(count), cudaMemcpyDeviceToHost),
                   "copy GPU buffer to host");
    }

private:
    std::size_t checked_bytes(std::size_t count) const {
        if (count > capacity_) {
            throw std::out_of_range("Copy exceeds GPU buffer capacity");
        }
        return count * sizeof(float);
    }

    float* data_ = nullptr;
    std::size_t capacity_;
};

}  // namespace cuda_backend
