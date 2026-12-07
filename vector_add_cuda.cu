#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>

// L2 Step 1. Fill in the index, bounds check, and addition in this kernel.
__global__ void vector_add(const float* a, const float* b, float* c, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < n){
        c[idx] = a[idx] + b[idx];
    }
}

namespace {

constexpr int kElementCount = 1000;
constexpr int kBlockSizes[] = {256, 128};
constexpr int kPaddedCount = 1024;  // Both launches cover 1024 thread indices.
constexpr std::size_t kDataBytes = kElementCount * sizeof(float);
constexpr std::size_t kPaddedBytes = kPaddedCount * sizeof(float);
constexpr int kWarmupRounds = 20;
constexpr int kKernelRounds = 1000;
constexpr int kRoundTripRounds = 100;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

bool run_case(int threads_per_block, const float* a, const float* b, float* c,
              float* d_a, float* d_b, float* d_c) {
    const int blocks = (kElementCount + threads_per_block - 1) / threads_per_block;

    const auto round_trip = [&](std::size_t bytes) {
        check_cuda(cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice), "copy A to GPU");
        check_cuda(cudaMemcpy(d_b, b, bytes, cudaMemcpyHostToDevice), "copy B to GPU");
        vector_add<<<blocks, threads_per_block>>>(d_a, d_b, d_c, kElementCount);
        check_cuda(cudaGetLastError(), "launch vector_add");
        // The blocking copy returns after the result is ready on the CPU.
        check_cuda(cudaMemcpy(c, d_c, bytes, cudaMemcpyDeviceToHost), "copy C to CPU");
    };

    // Guard the logical end of C to catch writes from the 24 extra threads.
    check_cuda(cudaMemset(d_c, 0, kPaddedBytes), "clear C for validation");
    round_trip(kPaddedBytes);
    for (int i = 0; i < kPaddedCount; ++i) {
        const float expected = i < kElementCount ? a[i] + b[i] : 0.0f;
        if (c[i] != expected) {
            std::cerr << "block=" << threads_per_block << " failed at c[" << i
                      << "]: expected " << expected << ", got " << c[i] << '\n';
            return false;
        }
    }
    std::cout << "block=" << threads_per_block << " grid=" << blocks << " PASS ("
              << kElementCount << " CPU matches, " << kPaddedCount - kElementCount
              << " guard elements intact)\n";

    for (int round = 0; round < kWarmupRounds; ++round) {
        round_trip(kDataBytes);
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check_cuda(cudaEventCreate(&start), "create start event");
    check_cuda(cudaEventCreate(&stop), "create stop event");
    check_cuda(cudaEventRecord(start), "record start event");
    for (int round = 0; round < kKernelRounds; ++round) {
        vector_add<<<blocks, threads_per_block>>>(d_a, d_b, d_c, kElementCount);
    }
    check_cuda(cudaGetLastError(), "launch vector_add for timing");
    check_cuda(cudaEventRecord(stop), "record stop event");
    check_cuda(cudaEventSynchronize(stop), "wait for stop event");
    float kernel_total_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&kernel_total_ms, start, stop), "read kernel time");
    check_cuda(cudaEventDestroy(start), "destroy start event");
    check_cuda(cudaEventDestroy(stop), "destroy stop event");

    const auto host_start = std::chrono::steady_clock::now();
    for (int round = 0; round < kRoundTripRounds; ++round) {
        round_trip(kDataBytes);
    }
    const auto host_stop = std::chrono::steady_clock::now();
    const double host_total_us = std::chrono::duration<double, std::micro>(host_stop - host_start).count();

    std::cout << std::fixed << std::setprecision(3)
              << "  device: " << kernel_total_ms * 1000.0 / kKernelRounds << " us/launch\n"
              << "  host:   " << host_total_us / kRoundTripRounds << " us/round trip\n";
    return true;
}

}  // namespace

int main() {
    float a[kPaddedCount];
    float b[kPaddedCount];
    float c[kPaddedCount];
    for (int i = 0; i < kPaddedCount; ++i) {
        // Binary fractions give exact, nonzero sums for this test.
        a[i] = 0.5f * i;
        b[i] = 0.25f * i + 1.0f;
    }

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    check_cuda(cudaMalloc(&d_a, kPaddedBytes), "allocate A");
    check_cuda(cudaMalloc(&d_b, kPaddedBytes), "allocate B");
    check_cuda(cudaMalloc(&d_c, kPaddedBytes), "allocate C");

    bool passed = true;
    for (const int block_size : kBlockSizes) {
        if (!run_case(block_size, a, b, c, d_a, d_b, d_c)) {
            passed = false;
        }
    }

    check_cuda(cudaFree(d_c), "free C");
    check_cuda(cudaFree(d_b), "free B");
    check_cuda(cudaFree(d_a), "free A");
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
