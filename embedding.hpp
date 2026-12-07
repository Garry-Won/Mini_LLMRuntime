#pragma once

#include "tensor.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

inline Tensor embedding(const std::vector<std::int32_t>& token_ids, const Tensor& weight) {
    const auto& weight_shape = weight.shape();
    if (weight_shape.size() != 2) {
        throw std::invalid_argument("Embedding weight must be a matrix");
    }
    if (token_ids.empty()) {
        throw std::invalid_argument("Embedding requires at least one token");
    }

    const std::size_t vocab_size = weight_shape[0];
    const std::size_t hidden_width = weight_shape[1];
    if (token_ids.size() > std::numeric_limits<std::size_t>::max() / hidden_width) {
        throw std::length_error("Embedding output element count overflows");
    }

    std::vector<float> output(token_ids.size() * hidden_width);
    const float* weight_data = weight.data();
    for (std::size_t position = 0; position < token_ids.size(); ++position) {
        const std::int32_t token_id = token_ids[position];
        if (token_id < 0 || static_cast<std::size_t>(token_id) >= vocab_size) {
            throw std::out_of_range("Embedding token ID is out of bounds");
        }

        const float* weight_row = weight_data + static_cast<std::size_t>(token_id) * hidden_width;
        float* output_row = output.data() + position * hidden_width;
        std::copy_n(weight_row, hidden_width, output_row);
    }
    return Tensor({token_ids.size(), hidden_width}, std::move(output));
}
