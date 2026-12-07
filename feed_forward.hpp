#pragma once

#include "linear.hpp"
#include "rms_norm.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

inline Tensor feed_forward(const Tensor& input, const Tensor& norm_weight,
                           const Tensor& gate_weight, const Tensor& up_weight,
                           const Tensor& down_weight, float epsilon) {
    if (input.shape().size() != 2 || gate_weight.shape().size() != 2 ||
        up_weight.shape().size() != 2 || down_weight.shape().size() != 2) {
        throw std::invalid_argument("Feed-forward input and projection weights must be matrices");
    }

    const std::size_t hidden_width = input.shape()[1];
    const std::size_t intermediate_width = gate_weight.shape()[0];
    if (gate_weight.shape()[1] != hidden_width || up_weight.shape() != gate_weight.shape()) {
        throw std::invalid_argument("Feed-forward gate and up weights must both be [F,H]");
    }
    if (down_weight.shape()[0] != hidden_width || down_weight.shape()[1] != intermediate_width) {
        throw std::invalid_argument("Feed-forward down weight must be [H,F]");
    }

    const Tensor normalized = rms_norm(input, norm_weight, epsilon);
    const Tensor gate = linear(normalized, gate_weight);
    const Tensor up = linear(normalized, up_weight);
    std::vector<float> gated(gate.numel());
    for (std::size_t i = 0; i < gated.size(); ++i) {
        const float value = gate.data()[i];
        const float exp_neg_abs = std::exp(-std::abs(value));
        const float sigmoid = (value >= 0.0f ? 1.0f : exp_neg_abs) / (1.0f + exp_neg_abs);
        gated[i] = (value * sigmoid) * up.data()[i];
    }

    const Tensor activated(gate.shape(), std::move(gated));
    return linear(activated, down_weight);
}
