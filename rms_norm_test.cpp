#include "embedding.hpp"
#include "rms_norm.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

bool matches(const char* label, const Tensor& result,
             const std::vector<std::size_t>& expected_shape,
             const std::vector<float>& expected_values) {
    if (result.shape() != expected_shape || result.numel() != expected_values.size()) {
        std::cerr << "unexpected shape for " << label << '\n';
        return false;
    }

    constexpr float tolerance = 1e-6f;
    for (std::size_t i = 0; i < expected_values.size(); ++i) {
        const float actual = result.data()[i];
        if (!std::isfinite(actual) || std::abs(actual - expected_values[i]) > tolerance) {
            std::cerr << label << " at offset " << i << ": expected " << expected_values[i]
                      << ", got " << actual << '\n';
            return false;
        }
    }
    return true;
}

bool rejects(const char* label, const Tensor& input, const Tensor& weight, float epsilon) {
    try {
        static_cast<void>(rms_norm(input, weight, epsilon));
    } catch (const std::invalid_argument&) {
        return true;
    }
    std::cerr << "accepted invalid " << label << '\n';
    return false;
}

int main() {
    const Tensor input({2, 3}, {1, 2, 2, -1, 0, -1});
    const Tensor weight({3}, {2, 1, 0.5f});
    if (!matches("two rows", rms_norm(input, weight, 1.0f), {2, 3},
                 {1, 1, 0.5f, -1.549193338f, 0, -0.387298335f})) {
        return 1;
    }

    const Tensor zero_row({1, 3}, {0, 0, 0});
    const Tensor single_channel({2, 1}, {3, -3});
    const Tensor single_weight({1}, {2});
    if (!matches("zero row", rms_norm(zero_row, weight, 1.0f), {1, 3}, {0, 0, 0}) ||
        !matches("single channel", rms_norm(single_channel, single_weight, 7.0f), {2, 1},
                 {1.5f, -1.5f})) {
        return 1;
    }

    const Tensor table({4, 3}, {2, 0, 1, -1, 3, 2, 0, 2, -3, 1, -2, 1});
    const Tensor hidden = embedding({2, 0, 2}, table);
    const Tensor hidden_weight({3}, {1, 2, 0.5f});
    if (!matches("embedding to rms norm", rms_norm(hidden, hidden_weight, 1.0f), {3, 3},
                 {0, 1.732050808f, -0.649519053f, 1.224744871f, 0, 0.306186218f,
                  0, 1.732050808f, -0.649519053f})) {
        return 1;
    }

    const Tensor max_input({1, 1}, {std::numeric_limits<float>::max()});
    const Tensor unit_weight({1}, {1});
    if (!matches("large finite input", rms_norm(max_input, unit_weight, 1.0f), {1, 1}, {1})) {
        return 1;
    }

    const Tensor rank_one_input({3}, {1, 2, 2});
    const Tensor rank_two_weight({1, 3}, {2, 1, 0.5f});
    if (!rejects("input rank", rank_one_input, weight, 1.0f) ||
        !rejects("weight rank", input, rank_two_weight, 1.0f) ||
        !rejects("weight width", input, single_weight, 1.0f) ||
        !rejects("zero epsilon", input, weight, 0.0f) ||
        !rejects("negative epsilon", input, weight, -1.0f) ||
        !rejects("infinite epsilon", input, weight, std::numeric_limits<float>::infinity()) ||
        !rejects("NaN epsilon", input, weight, std::numeric_limits<float>::quiet_NaN())) {
        return 1;
    }

    std::cout << "rms_norm ok\n";
    return 0;
}
