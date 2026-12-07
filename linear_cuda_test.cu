#include "linear.hpp"
#include "linear_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <vector>

namespace {

using cuda_backend::GpuBuffer;

bool check_cublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::cerr << operation << ": " << cublasGetStatusName(status) << '\n';
        return false;
    }
    return true;
}

bool run_case(const char* label, cublasHandle_t handle, const Tensor& input, const Tensor& weight,
              GpuBuffer& d_input, const GpuBuffer& d_weight, GpuBuffer& d_output) {
    const int tokens = static_cast<int>(input.shape()[0]);
    const int input_width = static_cast<int>(input.shape()[1]);
    const int output_width = static_cast<int>(weight.shape()[0]);
    const char* route = tokens == 1 ? "GEMV" : "GEMM";
    const Tensor expected = linear(input, weight);
    std::vector<float> actual(expected.numel());
    d_input.copy_from_host(input.data(), input.numel());
    cuda_backend::check_cuda(cudaMemset(d_output.data(), 0xff, actual.size() * sizeof(float)),
                             "initialize projection output");

    const cublasStatus_t status =
        cuda_backend::linear_cuda(handle, tokens, input_width, output_width, d_input, d_weight, d_output);
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::cerr << label << ' ' << route << " failed: " << cublasGetStatusName(status) << '\n';
        return false;
    }
    d_output.copy_to_host(actual.data(), actual.size());

    constexpr float tolerance = 1e-5f;
    float max_abs_error = 0.0f;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const float reference = expected.data()[i];
        const float error = std::abs(actual[i] - reference);
        if (!std::isfinite(actual[i]) || error > tolerance + tolerance * std::abs(reference)) {
            std::cerr << label << ' ' << route << " failed at [" << i / output_width << ','
                      << i % output_width << "]: expected " << reference << ", got " << actual[i] << '\n';
            return false;
        }
        max_abs_error = std::max(max_abs_error, error);
    }

    std::cout << label << ' ' << route << " [" << tokens << ',' << input_width << "] -> ["
              << tokens << ',' << output_width << "] PASS, max_abs_error=" << max_abs_error << '\n';
    return true;
}

bool run_pair(const char* label, cublasHandle_t handle, const Tensor& single,
              const Tensor& multiple, const Tensor& weight) {
    GpuBuffer d_input(multiple.numel());
    GpuBuffer d_weight(weight.numel());
    GpuBuffer d_output(multiple.shape()[0] * weight.shape()[0]);
    d_weight.copy_from_host(weight.data(), weight.numel());

    const bool single_ok = run_case(label, handle, single, weight, d_input, d_weight, d_output);
    const bool multiple_ok = run_case(label, handle, multiple, weight, d_input, d_weight, d_output);
    return single_ok && multiple_ok;
}

std::vector<float> projection_values(std::size_t count, int phase) {
    std::vector<float> values(count);
    for (std::size_t i = 0; i < count; ++i) {
        const int pattern = static_cast<int>((13 * i + phase) % 37) - 18;
        values[i] = static_cast<float>(pattern) * 0.03f;
    }
    return values;
}

bool run_tests(cublasHandle_t handle) {
    const Tensor toy_single({1, 3}, {1, 2, -1});
    const Tensor toy_multiple({2, 3}, {1, 2, -1, 0, -1, 2});
    const Tensor toy_weight({4, 3}, {2, 0, 1, -1, 3, 2, 0, 2, -3, 1, -2, 1});
    const bool toy_ok = run_pair("non-square", handle, toy_single, toy_multiple, toy_weight);

    // Key projection in SmolLM2-135M has 3 KV heads of width 64.
    constexpr std::size_t input_width = 576;
    constexpr std::size_t output_width = 3 * 64;
    constexpr std::size_t tokens = 4;
    const Tensor single({1, input_width}, projection_values(input_width, 0));
    const Tensor multiple({tokens, input_width}, projection_values(tokens * input_width, 0));
    const Tensor weight({output_width, input_width}, projection_values(output_width * input_width, 7));
    const bool projection_ok = run_pair("key projection", handle, single, multiple, weight);
    return toy_ok && projection_ok;
}

}  // namespace

int main() {
    cublasHandle_t handle = nullptr;
    if (!check_cublas(cublasCreate(&handle), "create cuBLAS handle")) {
        return EXIT_FAILURE;
    }

    bool passed = false;
    try {
        int version = 0;
        if (check_cublas(cublasGetVersion(handle, &version), "get cuBLAS version") &&
            check_cublas(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH), "set FP32 math mode")) {
            std::cout << "cuBLAS version " << version << '\n';
            passed = run_tests(handle);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
    }
    const bool destroyed = check_cublas(cublasDestroy(handle), "destroy cuBLAS handle");
    return passed && destroyed ? EXIT_SUCCESS : EXIT_FAILURE;
}
