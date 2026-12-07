#include "qkv.hpp"

#include <cstddef>
#include <exception>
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

    for (std::size_t i = 0; i < expected_values.size(); ++i) {
        if (result.data()[i] != expected_values[i]) {
            std::cerr << label << " at offset " << i << ": expected " << expected_values[i]
                      << ", got " << result.data()[i] << '\n';
            return false;
        }
    }
    return true;
}

template <typename ExpectedException, typename Operation>
bool rejects(const char* label, Operation operation) {
    try {
        operation();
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
    const Tensor input({2, 2}, {1, 2, -1, 3});
    const Tensor q_weight({4, 2}, {1, 0, 0, 1, 1, 1, 2, -1});
    const Tensor k_weight({2, 2}, {1, 1, 1, -1});
    const Tensor v_weight({2, 2}, {0, 2, -1, 0});

    const auto projection = project_qkv(input, q_weight, k_weight, v_weight, 2, 1, 2);
    if (!matches("Q", projection.q, {2, 2, 2}, {1, 2, 3, 0, -1, 3, 2, -5}) ||
        !matches("K", projection.k, {2, 1, 2}, {3, -1, 2, -4}) ||
        !matches("V", projection.v, {2, 1, 2}, {4, -1, 6, 1})) {
        return 1;
    }

    const Tensor single_token({1, 2}, {-1, 3});
    const auto single = project_qkv(single_token, q_weight, k_weight, v_weight, 2, 1, 2);
    if (!matches("single-token Q", single.q, {1, 2, 2}, {-1, 3, 2, -5}) ||
        !matches("single-token K", single.k, {1, 1, 2}, {2, -4}) ||
        !matches("single-token V", single.v, {1, 1, 2}, {6, 1})) {
        return 1;
    }

    const Tensor three_q_heads({6, 2}, std::vector<float>(12, 0.0f));
    const Tensor wrong_hidden_width({2, 3}, std::vector<float>(6, 0.0f));
    const auto max_size = std::numeric_limits<std::size_t>::max();
    if (!rejects<std::invalid_argument>("zero KV heads", [&] {
            static_cast<void>(project_qkv(input, q_weight, k_weight, v_weight, 2, 0, 2));
        }) ||
        !rejects<std::invalid_argument>("nondivisible head counts", [&] {
            static_cast<void>(project_qkv(input, three_q_heads, q_weight, q_weight, 3, 2, 2));
        }) ||
        !rejects<std::invalid_argument>("Q output width", [&] {
            static_cast<void>(project_qkv(input, k_weight, k_weight, v_weight, 2, 1, 2));
        }) ||
        !rejects<std::invalid_argument>("K output width", [&] {
            static_cast<void>(project_qkv(input, q_weight, q_weight, v_weight, 2, 1, 2));
        }) ||
        !rejects<std::invalid_argument>("V output width", [&] {
            static_cast<void>(project_qkv(input, q_weight, k_weight, q_weight, 2, 1, 2));
        }) ||
        !rejects<std::invalid_argument>("V hidden width", [&] {
            static_cast<void>(project_qkv(input, q_weight, k_weight, wrong_hidden_width, 2, 1, 2));
        }) ||
        !rejects<std::length_error>("Q projection width overflow", [&] {
            static_cast<void>(project_qkv(input, q_weight, k_weight, v_weight, max_size, 1, 2));
        })) {
        return 1;
    }

    const std::vector<float> values{1, 2, 3, 4, 5, 6};
    Tensor tensor({2, 3}, values);
    const float* original_data = tensor.data();
    tensor.reshape({3, 2});
    if (!matches("reshaped tensor", tensor, {3, 2}, values) ||
        !rejects<std::invalid_argument>("reshape element count", [&] { tensor.reshape({2, 2}); }) ||
        !matches("tensor after rejected reshape", tensor, {3, 2}, values)) {
        return 1;
    }
    if (tensor.data() != original_data) {
        std::cerr << "reshape replaced the data buffer\n";
        return 1;
    }

    std::cout << "qkv ok\n";
    return 0;
}
