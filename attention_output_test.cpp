#include "attention.hpp"
#include "attention_output.hpp"
#include "qkv.hpp"
#include "rms_norm.hpp"
#include "rope.hpp"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

bool matches(const char* label, const Tensor& output, const std::vector<std::size_t>& shape,
             const std::vector<float>& expected) {
    if (output.shape() != shape ||
        !std::equal(expected.begin(), expected.end(), output.data(), output.data() + output.numel())) {
        std::cerr << label << " produced an unexpected shape or value\n";
        return false;
    }
    return true;
}

bool rejects(const char* label, const Tensor& attended, const Tensor& weight, const Tensor& residual) {
    try {
        static_cast<void>(attention_output(attended, weight, residual));
    } catch (const std::invalid_argument&) {
        return true;
    }
    std::cerr << "accepted invalid " << label << '\n';
    return false;
}

int main() {
    const Tensor attended({2, 2, 2}, {1, 2, 3, 4, -1, 0, 2, 1});
    const Tensor weight({3, 4}, {
        1, 0, 0, 1,
        0, 1, -1, 0,
        2, 0, 1, -1
    });
    const Tensor residual({2, 3}, {10, 20, 30, -2, 4, 6});
    const Tensor zero_residual({2, 3}, std::vector<float>(6, 0.0f));
    if (!matches("head order and projection", attention_output(attended, weight, zero_residual),
                 {2, 3}, {5, -1, 1, 0, -2, -1}) ||
        !matches("projected output and residual", attention_output(attended, weight, residual),
                 {2, 3}, {15, 19, 31, -2, 2, 5})) {
        return 1;
    }

    const Tensor layer_input({1, 2}, {1, 2});
    const Tensor norm_weight({2}, {1, 1});
    const Tensor normalized = rms_norm(layer_input, norm_weight, 1.5f);
    const Tensor query_weight({4, 2}, {1, 0, 0, 1, 1, 0, 0, 1});
    const Tensor key_weight({2, 2}, {1, 0, 0, 1});
    const Tensor value_weight({2, 2}, {0, 2, -1, 0});
    const QkvProjection qkv = project_qkv(normalized, query_weight, key_weight, value_weight, 2, 1, 2);
    const Tensor query = rope(qkv.q, {0}, 100000.0);
    const Tensor key = rope(qkv.k, {0}, 100000.0);
    const Tensor output_weight({2, 4}, {1, 0, 1, 0, 0, 1, 0, -1});
    if (!matches("attention sublayer keeps pre-norm input as the residual",
                 attention_output(causal_gqa(query, key, qkv.v), output_weight, layer_input),
                 {1, 2}, {5, 2})) {
        return 1;
    }

    const Tensor wrong_width({3, 3}, std::vector<float>(9, 0.0f));
    const Tensor wrong_hidden({2, 2}, std::vector<float>(4, 0.0f));
    if (!rejects("heads rank", residual, weight, residual) ||
        !rejects("weight rank", attended, attended, residual) ||
        !rejects("residual rank", attended, weight, attended) ||
        !rejects("weight width", attended, wrong_width, residual) ||
        !rejects("residual token count", attended, weight, layer_input) ||
        !rejects("residual hidden width", attended, weight, wrong_hidden)) {
        return 1;
    }

    std::cout << "attention output ok\n";
    return 0;
}
