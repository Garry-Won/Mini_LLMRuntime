#pragma once

#include "tensor.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

inline Tensor rope(const Tensor& input, const std::vector<std::size_t>& positions, double theta) {
    const auto& shape = input.shape();
    if (shape.size() != 3 || shape[2] % 2 != 0) {
        throw std::invalid_argument("RoPE requires a [tokens, heads, even head dimension] tensor");
    }
    if (positions.size() != shape[0]) {
        throw std::invalid_argument("RoPE position count must match the token count");
    }
    if (!std::isfinite(theta) || theta < 1.0) {
        throw std::invalid_argument("RoPE theta must be finite and at least one");
    }

    const std::size_t tokens = shape[0];
    const std::size_t heads = shape[1];
    const std::size_t head_dim = shape[2];
    const std::size_t half_dim = head_dim / 2;
    std::vector<double> inverse_frequencies(half_dim);
    for (std::size_t pair = 0; pair < half_dim; ++pair) {
        const double exponent = -2.0 * static_cast<double>(pair) / static_cast<double>(head_dim);
        inverse_frequencies[pair] = std::pow(theta, exponent);
    }

    std::vector<float> output(input.numel());
    const float* values = input.data();
    for (std::size_t token = 0; token < tokens; ++token) {
        const double position = static_cast<double>(positions[token]);
        for (std::size_t pair = 0; pair < half_dim; ++pair) {
            const double angle = position * inverse_frequencies[pair];
            const double cosine = std::cos(angle);
            const double sine = std::sin(angle);
            for (std::size_t head = 0; head < heads; ++head) {
                const std::size_t offset = (token * heads + head) * head_dim;
                const auto first = offset + pair;
                const auto second = first + half_dim;
                const double a = values[first];
                const double b = values[second];
                output[first] = static_cast<float>(a * cosine - b * sine);
                output[second] = static_cast<float>(a * sine + b * cosine);
            }
        }
    }
    return Tensor(shape, std::move(output));
}
