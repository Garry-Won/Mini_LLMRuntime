#include <cuda_runtime.h>

#include "rms_norm.hpp"
#include "rms_norm_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <utility>
#include <vector>

namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

bool run_case(const char* label, const Tensor& input, const Tensor& weight,
              float epsilon, const Tensor& expected) {
    const int rows = static_cast<int>(input.shape()[0]);
    const int hidden_width = static_cast<int>(input.shape()[1]);
    const std::size_t matrix_bytes = input.numel() * sizeof(float);
    const std::size_t weight_bytes = weight.numel() * sizeof(float);
    std::vector<float> output(input.numel());

    float* d_input = nullptr;
    float* d_weight = nullptr;
    float* d_output = nullptr;
    check_cuda(cudaMalloc(&d_input, matrix_bytes), "allocate input");
    check_cuda(cudaMalloc(&d_weight, weight_bytes), "allocate weight");
    check_cuda(cudaMalloc(&d_output, matrix_bytes), "allocate output");
    check_cuda(cudaMemcpy(d_input, input.data(), matrix_bytes, cudaMemcpyHostToDevice), "copy input");
    check_cuda(cudaMemcpy(d_weight, weight.data(), weight_bytes, cudaMemcpyHostToDevice), "copy weight");
    // Fill with NaNs so unwritten output is detected even on a zero row.
    check_cuda(cudaMemset(d_output, 0xff, matrix_bytes), "initialize output");

    constexpr int threads_per_block = 32;
    const int blocks = (rows + threads_per_block - 1) / threads_per_block;
    cuda_backend::rms_norm_rows<<<blocks, threads_per_block>>>(
        d_input, d_weight, d_output, rows, hidden_width, epsilon);
    check_cuda(cudaGetLastError(), "launch rms_norm_rows");
    check_cuda(cudaMemcpy(output.data(), d_output, matrix_bytes, cudaMemcpyDeviceToHost), "copy output");

    check_cuda(cudaFree(d_output), "free output");
    check_cuda(cudaFree(d_weight), "free weight");
    check_cuda(cudaFree(d_input), "free input");

    constexpr float atol = 1e-5f;
    constexpr float rtol = 1e-5f;
    float max_abs_error = 0.0f;
    for (std::size_t i = 0; i < output.size(); ++i) {
        const float reference = expected.data()[i];
        const float error = std::abs(output[i] - reference);
        if (!std::isfinite(output[i]) || error > atol + rtol * std::abs(reference)) {
            std::cerr << label << " failed at [" << i / hidden_width << ',' << i % hidden_width
                      << "]: expected " << reference << ", got " << output[i] << '\n';
            return false;
        }
        max_abs_error = std::max(max_abs_error, error);
    }
    std::cout << label << " [" << rows << ',' << hidden_width << "] PASS, max_abs_error="
              << max_abs_error << '\n';
    return true;
}

}  // namespace

int main() {
    const Tensor small_input({3, 3}, {1, 2, 2, -1, 0, -1, 0, 0, 0});
    const Tensor small_weight({3}, {2, 1, 0.5f});
    const Tensor hand_expected({3, 3}, {1, 1, 0.5f, -1.549193338f, 0, -0.387298335f, 0, 0, 0});
    const bool small_ok = run_case("hand example", small_input, small_weight, 1.0f, hand_expected);

    constexpr int rows = 3;
    constexpr int hidden_width = 576;
    constexpr float epsilon = 1e-5f;
    std::vector<float> values(rows * hidden_width);
    std::vector<float> scales(hidden_width);
    for (int h = 0; h < hidden_width; ++h) {
        scales[h] = 0.75f + (h % 7) * 0.125f;
        for (int row = 0; row < rows; ++row) {
            values[row * hidden_width + h] = ((h + 3 * row) % 17 - 8) * (row + 1) * 0.03125f;
        }
    }
    const Tensor input({rows, hidden_width}, std::move(values));
    const Tensor weight({hidden_width}, std::move(scales));
    const Tensor cpu_expected = rms_norm(input, weight, epsilon);
    const bool wide_ok = run_case("CPU comparison", input, weight, epsilon, cpu_expected);

    return small_ok && wide_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
