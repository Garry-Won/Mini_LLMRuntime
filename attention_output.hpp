#pragma once

#include "linear.hpp"

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

inline Tensor attention_output(Tensor attended, const Tensor& weight, const Tensor& residual) {
    if (attended.shape().size() != 3 || weight.shape().size() != 2 ||
        residual.shape().size() != 2) {
        throw std::invalid_argument("Attention output requires rank-3 heads and rank-2 weight and residual");
    }

    const std::size_t tokens = attended.shape()[0];
    const std::size_t combined_width = attended.shape()[1] * attended.shape()[2];
    if (weight.shape()[1] != combined_width) {
        throw std::invalid_argument("Attention output weight width must match the combined heads");
    }
    if (residual.shape()[0] != tokens || residual.shape()[1] != weight.shape()[0]) {
        throw std::invalid_argument("Attention residual shape must match the projected output");
    }

    attended.reshape({tokens, combined_width});
    const Tensor projected = linear(attended, weight);
    std::vector<float> output(projected.numel());
    for (std::size_t i = 0; i < output.size(); ++i) {
        output[i] = projected.data()[i] + residual.data()[i];
    }
    return Tensor(residual.shape(), std::move(output));
}
