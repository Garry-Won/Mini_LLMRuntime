#include "feed_forward.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

bool matches(const char* label, const Tensor& result, const std::vector<std::size_t>& shape,
             const std::vector<float>& expected) {
    if (result.shape() != shape || result.numel() != expected.size()) {
        std::cerr << label << " produced an unexpected shape\n";
        return false;
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const float actual = result.data()[i];
        if (!(std::abs(actual - expected[i]) <= 1e-6f)) {
            std::cerr << label << " at " << i << ": expected " << expected[i]
                      << ", got " << actual << '\n';
            return false;
        }
    }
    return true;
}

bool rejects(const char* label, const Tensor& input, const Tensor& norm_weight,
             const Tensor& gate_weight, const Tensor& up_weight, const Tensor& down_weight) {
    try {
        static_cast<void>(feed_forward(input, norm_weight, gate_weight, up_weight, down_weight, 1.5f));
    } catch (const std::invalid_argument&) {
        return true;
    }
    std::cerr << "accepted invalid " << label << '\n';
    return false;
}

int main() {
    const Tensor input({2, 2}, {1, 2, -1, -2});
    const Tensor norm_weight({2}, {2, 1});
    const Tensor gate_weight({3, 2}, {1, 0, -1, 0, 1, -1});
    const Tensor up_weight({3, 2}, {0, 2, 0, 3, 3, 1});
    const Tensor down_weight({2, 3}, {1, 1, 0, 0, -1, 2});
    if (!matches("RMSNorm and SwiGLU",
                 feed_forward(input, norm_weight, gate_weight, up_weight, down_weight, 1.5f),
                 {2, 2}, {0.65529289f, 0.80682426f, -1.65529289f, 2.19317574f})) {
        return 1;
    }

    const Tensor scalar_input({1, 1}, {1});
    const Tensor scalar_norm({1}, {2});
    const Tensor large_gate({2, 1}, {1000, -1000});
    const Tensor scalar_up({2, 1}, {2, 2});
    const Tensor scalar_down({1, 2}, {1, 1});
    if (!matches("large positive and negative gates",
                 feed_forward(scalar_input, scalar_norm, large_gate, scalar_up, scalar_down, 3.0f),
                 {1, 1}, {2000.0f})) {
        return 1;
    }

    if (!rejects("input rank", norm_weight, norm_weight, gate_weight, up_weight, down_weight) ||
        !rejects("norm width", input, scalar_norm, gate_weight, up_weight, down_weight) ||
        !rejects("gate rank", input, norm_weight, norm_weight, up_weight, down_weight) ||
        !rejects("gate hidden width", input, norm_weight, scalar_up, scalar_up, down_weight) ||
        !rejects("up intermediate width", input, norm_weight, gate_weight, input, down_weight) ||
        !rejects("down input width", input, norm_weight, gate_weight, up_weight, input) ||
        !rejects("down output width", input, norm_weight, gate_weight, up_weight, gate_weight)) {
        return 1;
    }

    std::cout << "feed forward ok\n";
    return 0;
}
