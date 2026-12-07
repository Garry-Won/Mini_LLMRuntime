#include "embedding.hpp"
#include "linear.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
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

template <typename ExpectedException>
bool rejects(const char* label, const std::vector<std::int32_t>& token_ids, const Tensor& weight) {
    try {
        static_cast<void>(embedding(token_ids, weight));
    } catch (const ExpectedException&) {
        return true;
    } catch (const std::exception& error) {
        std::cerr << "wrong exception for " << label << ": " << error.what() << '\n';
        return false;
    }
    std::cerr << "accepted invalid " << label << '\n';
    return false;
}

int main() {
    const Tensor weight({4, 3}, {
        2, 0, 1,
        -1, 3, 2,
        0, 2, -3,
        1, -2, 1
    });
    const Tensor hidden = embedding({2, 0, 2}, weight);
    if (!matches("repeated token ID", hidden, {3, 3}, {0, 2, -3, 2, 0, 1, 0, 2, -3}) ||
        !matches("last token ID", embedding({3}, weight), {1, 3}, {1, -2, 1})) {
        return 1;
    }

    // Exercise the two module interfaces with the same weight tensor.
    const Tensor logits = linear(hidden, weight);
    if (!matches("embedding to linear", logits, {3, 4},
                 {-3, 0, 13, -7, 5, 0, -3, 3, -3, 0, 13, -7})) {
        return 1;
    }

    const Tensor rank_one({3}, {2, 0, 1});
    if (!rejects<std::invalid_argument>("empty token sequence", {}, weight) ||
        !rejects<std::invalid_argument>("weight rank", {0}, rank_one) ||
        !rejects<std::out_of_range>("negative token ID", {0, -1}, weight) ||
        !rejects<std::out_of_range>("token ID equal to vocabulary size", {4}, weight)) {
        return 1;
    }

    std::cout << "embedding ok\n";
    return 0;
}
