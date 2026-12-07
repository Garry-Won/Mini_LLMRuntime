#pragma once

#include "tensor.hpp"

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

inline Tensor linear(const Tensor& input, const Tensor& weight) {
    const auto& input_shape = input.shape();
    const auto& weight_shape = weight.shape();
    if (input_shape.size() != 2 || weight_shape.size() != 2) {
        throw std::invalid_argument("Linear input and weight must be matrices");
    }

    const std::size_t rows = input_shape[0];
    const std::size_t input_width = input_shape[1];
    const std::size_t output_width = weight_shape[0];
    if (weight_shape[1] != input_width) {
        throw std::invalid_argument("Linear input and weight widths do not match");
    }
    if (rows > std::numeric_limits<std::size_t>::max() / output_width) {
        throw std::length_error("Linear output element count overflows");
    }

    std::vector<float> output(rows * output_width);
    for (std::size_t row = 0; row < rows; ++row) {
        const float* input_row = input.data() + row * input_width;
        for (std::size_t column = 0; column < output_width; ++column) {
            const float* weight_row = weight.data() + column * input_width;
            double sum = 0.0;
            for (std::size_t k = 0; k < input_width; ++k) {
                sum += static_cast<double>(input_row[k]) * weight_row[k];
            }
            output[row * output_width + column] = static_cast<float>(sum);
        }
    }
    return Tensor({rows, output_width}, std::move(output));
}
