#include "transformer_block.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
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

int main() {
    const TransformerBlockConfig config{2, 1, 2, 1.5f, 100000.0};
    TransformerBlockWeights weights{
        Tensor({2}, {1, 1}),                    // attention_norm
        Tensor({4, 2}, {1, 0, 0, 1, 1, 0, 0, 1}), // query
        Tensor({2, 2}, {1, 0, 0, 1}),            // key
        Tensor({2, 2}, {0, 2, -1, 0}),           // value
        Tensor({2, 4}, {1, 0, 1, 0, 0, 1, 0, -1}), // attention_out
        Tensor({2}, {1, 2}),                     // ffn_norm
        Tensor({1, 2}, {0, 1}),                  // gate
        Tensor({1, 2}, {0, 2}),                  // up
        Tensor({2, 1}, {2, -1})                  // down
    };

    const Tensor input({1, 2}, {1, 2});
    const TransformerBlockOutput result = transformer_block(input, {0}, weights, config);
    if (!matches("first residual", result.after_attention, {1, 2}, {5, 2}) ||
        !matches("second residual", result.output, {1, 2}, {7.92423431f, 0.53788284f})) {
        return 1;
    }

    const Tensor two_tokens({2, 2}, {1, 2, 3, -1});
    const TransformerBlockOutput extended = transformer_block(two_tokens, {0, 1}, weights, config);
    if (extended.after_attention.shape() != two_tokens.shape() ||
        extended.output.shape() != two_tokens.shape() ||
        extended.after_attention.at({0, 0}) != result.after_attention.at({0, 0}) ||
        extended.after_attention.at({0, 1}) != result.after_attention.at({0, 1}) ||
        extended.output.at({0, 0}) != result.output.at({0, 0}) ||
        extended.output.at({0, 1}) != result.output.at({0, 1})) {
        std::cerr << "appending a token affected the first row\n";
        return 1;
    }

    weights.attention_out = Tensor({2, 4}, std::vector<float>(8, 0.0f));
    weights.down = Tensor({2, 1}, {0, 0});
    const TransformerBlockOutput zero_branches = transformer_block(two_tokens, {0, 1}, weights, config);
    if (!matches("zero attention branch", zero_branches.after_attention, {2, 2}, {1, 2, 3, -1}) ||
        !matches("zero feed-forward branch", zero_branches.output, {2, 2}, {1, 2, 3, -1})) {
        return 1;
    }

    std::cout << "transformer block ok\n";
    return 0;
}
