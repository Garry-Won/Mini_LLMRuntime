#include "attention.hpp"

#include <algorithm>
#include <cmath>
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

    constexpr float tolerance = 1e-5f;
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

bool rejects(const char* label, const Tensor& query, const Tensor& key, const Tensor& value) {
    try {
        static_cast<void>(causal_gqa(query, key, value));
    } catch (const std::invalid_argument&) {
        return true;
    }
    std::cerr << "accepted invalid " << label << '\n';
    return false;
}

int main() {
    const float scaled_score = static_cast<float>(std::sqrt(2.0) * std::log(3.0));
    const Tensor query({2, 4, 2}, {
        1, 1, 1, 1, 1, 1, 1, 1,
        scaled_score, 0, 0, 0, 0, scaled_score, 0, 0
    });
    const Tensor key({2, 2, 2}, {0, 0, 0, 0, 1, 0, 0, 1});
    const Tensor value({2, 2, 2}, {2, 4, 20, 40, 6, 8, 60, 80});

    const Tensor output = causal_gqa(query, key, value);
    if (!matches("causal groups", output, {2, 4, 2}, {
            2, 4, 2, 4, 20, 40, 20, 40,
            5, 7, 4, 6, 50, 70, 40, 60
        })) {
        return 1;
    }

    const Tensor changed_key({2, 2, 2}, {0, 0, 0, 0, 100, -20, 30, 40});
    const Tensor changed_value({2, 2, 2}, {2, 4, 20, 40, 100, 200, 300, 400});
    const Tensor changed_output = causal_gqa(query, changed_key, changed_value);
    constexpr std::size_t elements_per_position = 4 * 2;
    if (changed_output.shape() != output.shape() ||
        !std::equal(output.data(), output.data() + elements_per_position, changed_output.data())) {
        std::cerr << "future key or value affected the first position\n";
        return 1;
    }
    if (changed_output.at({1, 1, 0}) != 51.0f) {
        std::cerr << "changed value did not reach the second position\n";
        return 1;
    }

    const Tensor single_query({1, 4, 2}, {1, 1, 1, 1, 1, 1, 1, 1});
    const Tensor single_key({1, 2, 2}, {7, -8, 9, -10});
    const Tensor single_value({1, 2, 2}, {2, 4, 20, 40});
    if (!matches("single position", causal_gqa(single_query, single_key, single_value), {1, 4, 2},
                 {2, 4, 2, 4, 20, 40, 20, 40})) {
        return 1;
    }

    const Tensor large_score_query({2, 1, 1}, {1, 1});
    const Tensor large_score_key({2, 1, 1}, {1000, 1002});
    const Tensor small_value({2, 1, 1}, {2, 6});
    if (!matches("stable softmax", causal_gqa(large_score_query, large_score_key, small_value),
                 {2, 1, 1}, {2, 5.52318831f})) {
        return 1;
    }

    const Tensor rank_two({2, 8}, std::vector<float>(16, 0.0f));
    const Tensor three_query_heads({2, 3, 2}, std::vector<float>(12, 0.0f));
    const Tensor wrong_head_dim({2, 2, 3}, std::vector<float>(12, 0.0f));
    if (!rejects("query rank", rank_two, key, value) ||
        !rejects("key/value shape", query, key, wrong_head_dim) ||
        !rejects("sequence length", query, single_key, single_value) ||
        !rejects("head dimension", query, wrong_head_dim, wrong_head_dim) ||
        !rejects("query heads per KV head", three_query_heads, key, value)) {
        return 1;
    }

    std::cout << "attention ok\n";
    return 0;
}
