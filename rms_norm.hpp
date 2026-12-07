#pragma once

#include "tensor.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

inline Tensor rms_norm(const Tensor& input, const Tensor& weight, float epsilon) {
    const auto& input_shape = input.shape();
    const auto& weight_shape = weight.shape();
    if (input_shape.size() != 2 || weight_shape.size() != 1) {
        throw std::invalid_argument("RMSNorm requires a matrix and a weight vector");
    }

    const std::size_t rows = input_shape[0];
    const std::size_t hidden_width = input_shape[1];
    if (weight_shape[0] != hidden_width) {
        throw std::invalid_argument("RMSNorm weight length must match the hidden width");
    }
    if (!std::isfinite(epsilon) || epsilon <= 0.0f) {
        throw std::invalid_argument("RMSNorm epsilon must be finite and positive");
    }

    std::vector<float> output(input.numel());
    const float* scales = weight.data();
    for (std::size_t row = 0; row < rows; ++row) {
        const float* input_row = input.data() + row * hidden_width;
        float* output_row = output.data() + row * hidden_width;

        double sum_squares = 0.0;
        for (std::size_t h = 0; h < hidden_width; ++h) {
            const double value = input_row[h];
            sum_squares += value * value;
        }

        const double mean_square = sum_squares / static_cast<double>(hidden_width);
        const double inverse_rms = 1.0 / std::sqrt(mean_square + epsilon);
        for (std::size_t h = 0; h < hidden_width; ++h) {
            output_row[h] = static_cast<float>(input_row[h] * inverse_rms * scales[h]);
        }
    }
    return Tensor(input_shape, std::move(output));
}
