#include "qkv.hpp"
#include "rope.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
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

bool rejects(const char* label, const Tensor& input,
             const std::vector<std::size_t>& positions, double theta) {
    try {
        static_cast<void>(rope(input, positions, theta));
    } catch (const std::invalid_argument&) {
        return true;
    }
    std::cerr << "accepted invalid " << label << '\n';
    return false;
}

int main() {
    constexpr double theta = 10000.0;
    const Tensor input({2, 1, 4}, {1, 2, 3, 4, 1, 2, 3, 4});
    if (!matches("half-dimension pairs", rope(input, {0, 1}, theta), {2, 1, 4},
                 {1, 2, 3, 4, -1.98411065f, 1.95990067f, 2.46237790f, 4.01979967f})) {
        return 1;
    }

    const Tensor hidden({1, 2}, {1, 2});
    const Tensor q_weight({4, 2}, {1, 0, 0, 1, 1, 1, 2, -1});
    const Tensor k_weight({2, 2}, {1, 1, 1, -1});
    const Tensor v_weight({2, 2}, {0, 2, -1, 0});
    const auto projection = project_qkv(hidden, q_weight, k_weight, v_weight, 2, 1, 2);

    // A single-token input can still have a nonzero position in the sequence.
    if (!matches("decode Q heads", rope(projection.q, {2}, 1.0), {1, 2, 2},
                 {-2.23474169f, 0.07700375f, -1.24844051f, 2.72789228f}) ||
        !matches("decode K head", rope(projection.k, {2}, 1.0), {1, 1, 2},
                 {-0.33914308f, 3.14403912f})) {
        return 1;
    }

    std::vector<float> long_context_values(64, 0.0f);
    long_context_values[1] = 1.0f;
    long_context_values[33] = 2.0f;
    const Tensor long_context({1, 1, 64}, std::move(long_context_values));
    std::vector<float> expected_long_context(64, 0.0f);
    expected_long_context[1] = 1.76488450f;
    expected_long_context[33] = -1.37301955f;
    if (!matches("long context", rope(long_context, {8191}, 100000.0), {1, 1, 64}, expected_long_context)) {
        return 1;
    }

    const Tensor rank_two({1, 4}, {1, 2, 3, 4});
    const Tensor odd_head_dim({1, 1, 3}, {1, 2, 3});
    if (!rejects("input rank", rank_two, {0}, theta) ||
        !rejects("odd head dimension", odd_head_dim, {0}, theta) ||
        !rejects("missing position", input, {0}, theta) ||
        !rejects("extra position", input, {0, 1, 2}, theta) ||
        !rejects("theta below one", input, {0, 1}, 0.5) ||
        !rejects("infinite theta", input, {0, 1}, std::numeric_limits<double>::infinity()) ||
        !rejects("NaN theta", input, {0, 1}, std::numeric_limits<double>::quiet_NaN())) {
        return 1;
    }

    std::cout << "rope ok\n";
    return 0;
}
