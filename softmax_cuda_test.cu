#include "softmax_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

__global__ void softmax_rows(const float* scores, float* probabilities, int rows, int width) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        const std::size_t offset = static_cast<std::size_t>(row) * width;
        stable_softmax_row(scores + offset, probabilities + offset, width);
    }
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

bool run_case(const char* label, const std::vector<float>& scores, int width) {
    const int rows = static_cast<int>(scores.size() / width);
    const std::size_t bytes = scores.size() * sizeof(float);
    std::vector<float> probabilities(scores.size());
    float* d_scores = nullptr;
    float* d_probabilities = nullptr;
    check_cuda(cudaMalloc(&d_scores, bytes), "allocate scores");
    check_cuda(cudaMalloc(&d_probabilities, bytes), "allocate probabilities");
    check_cuda(cudaMemcpy(d_scores, scores.data(), bytes, cudaMemcpyHostToDevice), "copy scores");
    check_cuda(cudaMemset(d_probabilities, 0xff, bytes), "initialize probabilities");

    constexpr int threads_per_block = 32;
    const int blocks = (rows + threads_per_block - 1) / threads_per_block;
    softmax_rows<<<blocks, threads_per_block>>>(d_scores, d_probabilities, rows, width);
    check_cuda(cudaGetLastError(), "launch softmax_rows");
    check_cuda(cudaMemcpy(probabilities.data(), d_probabilities, bytes, cudaMemcpyDeviceToHost),
               "copy probabilities");
    check_cuda(cudaFree(d_probabilities), "free probabilities");
    check_cuda(cudaFree(d_scores), "free scores");

    constexpr double tolerance = 1e-5;
    double max_abs_error = 0.0;
    double max_sum_error = 0.0;
    for (int row = 0; row < rows; ++row) {
        const std::size_t offset = static_cast<std::size_t>(row) * width;
        const float* input_row = scores.data() + offset;
        const double max_score = *std::max_element(input_row, input_row + width);
        double expected_sum = 0.0;
        for (int i = 0; i < width; ++i) {
            expected_sum += std::exp(input_row[i] - max_score);
        }

        double probability_sum = 0.0;
        for (int i = 0; i < width; ++i) {
            const double expected = std::exp(input_row[i] - max_score) / expected_sum;
            const float actual = probabilities[offset + i];
            const double error = std::abs(actual - expected);
            if (!std::isfinite(actual) || actual < 0.0f || actual > 1.0f ||
                error > tolerance + tolerance * std::abs(expected)) {
                std::cerr << label << " failed at [" << row << ',' << i << "]: expected "
                          << expected << ", got " << actual << '\n';
                return false;
            }
            probability_sum += actual;
            max_abs_error = std::max(max_abs_error, error);
        }

        const double sum_error = std::abs(probability_sum - 1.0);
        if (sum_error > tolerance) {
            std::cerr << label << " row " << row << " probabilities sum to " << probability_sum << '\n';
            return false;
        }
        max_sum_error = std::max(max_sum_error, sum_error);
    }

    std::cout << label << " [" << rows << ',' << width << "] PASS, max_abs_error="
              << max_abs_error << ", max_sum_error=" << max_sum_error << '\n';
    return true;
}

std::vector<float> make_scores(int rows, int width) {
    std::vector<float> scores(static_cast<std::size_t>(rows) * width);
    for (int row = 0; row < rows; ++row) {
        for (int i = 0; i < width; ++i) {
            scores[static_cast<std::size_t>(row) * width + i] =
                1000.0f + ((i + 3 * row) % 97 - 48) * 0.125f;
        }
    }
    return scores;
}

}  // namespace

int main() {
    const bool single_ok = run_case("single key", {-1000.0f, 1000.0f}, 1);
    const bool small_ok = run_case("large and shifted scores", {
        1000.0f, 1001.0f, 1002.0f,
        0.0f, 1.0f, 2.0f,
        -1000.0f, -999.0f, -998.0f,
        -1000.0f, -1000.0f, -1000.0f,
        -1000.0f, 0.0f, 1000.0f,
    }, 3);
    const bool batch_ok = run_case("multiple blocks", make_scores(35, 257), 257);
    const bool long_ok = run_case("long row", make_scores(1, 8192), 8192);
    return single_ok && small_ok && batch_ok && long_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
