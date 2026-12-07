#include "tensor.hpp"

#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

bool rejects(const char* label, const std::vector<std::size_t>& shape,
             const std::vector<float>& values) {
    try {
        static_cast<void>(Tensor(shape, values));
    } catch (const std::invalid_argument&) {
        return true;
    }
    std::cerr << "accepted invalid " << label << '\n';
    return false;
}

template <typename ExpectedException>
bool rejects_index(const char* label, const Tensor& tensor,
                   const std::vector<std::size_t>& indices) {
    try {
        static_cast<void>(tensor.at(indices));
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
    std::vector<std::size_t> shape{2, 3};
    std::vector<float> values{1, 2, 3, 4, 5, 6};
    const Tensor weights(shape, values);

    shape[0] = 1;
    values[0] = 99.0f;

    if (weights.shape() != std::vector<std::size_t>{2, 3} ||
        weights.numel() != 6 || weights.data() == nullptr) {
        std::cerr << "unexpected shape or storage size\n";
        return 1;
    }

    for (std::size_t i = 0; i < weights.numel(); ++i) {
        if (weights.data()[i] != static_cast<float>(i + 1)) {
            std::cerr << "unexpected value at offset " << i << '\n';
            return 1;
        }
    }

    if (weights.at({0, 0}) != 1.0f || weights.at({1, 0}) != 4.0f ||
        weights.at({1, 2}) != 6.0f) {
        std::cerr << "unexpected value at a 2D coordinate\n";
        return 1;
    }

    const Tensor scale({3}, {0.25f, 0.5f, 1.0f});
    const Tensor activations({2, 3, 4}, {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
        13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24
    });
    if (scale.at({1}) != 0.5f || activations.at({1, 1, 2}) != 19.0f) {
        std::cerr << "unexpected value at a 1D or 3D coordinate\n";
        return 1;
    }

    if (!rejects_index<std::invalid_argument>("too few indices", weights, {1}) ||
        !rejects_index<std::invalid_argument>("too many indices", weights, {0, 0, 0}) ||
        !rejects_index<std::out_of_range>("row index", weights, {2, 0}) ||
        !rejects_index<std::out_of_range>("column index", weights, {0, 3})) {
        return 1;
    }

    const auto max_size = std::numeric_limits<std::size_t>::max();
    if (!rejects("empty shape", {}, {}) ||
        !rejects("zero axis", {2, 0}, {}) ||
        !rejects("element count", {2, 3}, {1}) ||
        !rejects("shape overflow", {max_size / 2 + 2, 2}, {1, 2})) {
        return 1;
    }

    std::cout << "tensor_storage ok\n";
    return 0;
}
