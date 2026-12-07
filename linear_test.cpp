#include "linear.hpp"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

bool matches(const char* label, const Tensor& result,
             const std::vector<std::size_t>& expected_shape,
             const std::vector<float>& expected_values) {
    if (result.shape() != expected_shape || result.numel() != expected_values.size()) {
        std::cerr << "unexpected shape for " << label << '\n';
        return false;
    }

    for (std::size_t i = 0; i < expected_values.size(); ++i) {
        if (result.data()[i] != expected_values[i]) {
            std::cerr << label << " at offset " << i << ": expected " << expected_values[i]
                      << ", got " << result.data()[i] << '\n';
            return false;
        }
    }
    return true;
}

bool rejects(const char* label, const Tensor& input, const Tensor& weight) {
    try {
        static_cast<void>(linear(input, weight));
    } catch (const std::invalid_argument&) {
        return true;
    }
    std::cerr << "accepted invalid " << label << '\n';
    return false;
}

int main() {
    const Tensor input({1, 3}, {1, 2, -1});
    const Tensor weight({4, 3}, {
        2, 0, 1,
        -1, 3, 2,
        0, 2, -3,
        1, -2, 1
    });
    const Tensor logits = linear(input, weight);
    if (!matches("single token", logits, {1, 4}, {1, 3, 7, -4})) {
        return 1;
    }

    const float* max_logit = std::max_element(logits.data(), logits.data() + logits.numel());
    if (max_logit - logits.data() != 2) {
        std::cerr << "unexpected top token ID\n";
        return 1;
    }

    const Tensor two_tokens({2, 3}, {1, 2, -1, 0, -1, 2});
    if (!matches("two tokens", linear(two_tokens, weight), {2, 4},
                 {1, 3, 7, -4, 2, 1, -8, 4})) {
        return 1;
    }

    const Tensor one_channel_input({2, 1}, {2, -3});
    const Tensor one_channel_weight({3, 1}, {4, 0, -2});
    if (!matches("one input channel", linear(one_channel_input, one_channel_weight), {2, 3},
                 {8, 0, -4, -12, 0, 6})) {
        return 1;
    }

    const Tensor cancellation_input({1, 3}, {100000000.0f, 1.0f, -100000000.0f});
    const Tensor unit_weight({1, 3}, {1, 1, 1});
    if (!matches("dot product cancellation", linear(cancellation_input, unit_weight), {1, 1}, {1})) {
        return 1;
    }

    const Tensor rank_one({3}, {1, 2, -1});
    if (!rejects("input rank", rank_one, weight) ||
        !rejects("weight rank", input, rank_one) ||
        !rejects("input width", one_channel_input, weight)) {
        return 1;
    }

    std::cout << "linear ok\n";
    return 0;
}
