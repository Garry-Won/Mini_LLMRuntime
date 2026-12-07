#pragma once

#include "linear.hpp"

#include <cstddef>
#include <limits>
#include <stdexcept>

struct QkvProjection {
    Tensor q;
    Tensor k;
    Tensor v;
};

inline QkvProjection project_qkv(const Tensor& input, const Tensor& query_weight,
                                 const Tensor& key_weight, const Tensor& value_weight,
                                 std::size_t query_heads, std::size_t kv_heads,
                                 std::size_t head_dim) {
    if (query_heads == 0 || kv_heads == 0 || head_dim == 0 || query_heads % kv_heads != 0) {
        throw std::invalid_argument("QKV requires positive dimensions and evenly grouped query heads");
    }
    if (query_heads > std::numeric_limits<std::size_t>::max() / head_dim) {
        throw std::length_error("QKV projection width overflows");
    }

    const auto project_heads = [&](const Tensor& weight, std::size_t heads) {
        const auto& weight_shape = weight.shape();
        if (weight_shape.size() != 2 || weight_shape[0] != heads * head_dim) {
            throw std::invalid_argument("QKV weight rows must match the projected head width");
        }

        Tensor projected = linear(input, weight);
        const std::size_t tokens = projected.shape()[0];
        projected.reshape({tokens, heads, head_dim});
        return projected;
    };

    return {project_heads(query_weight, query_heads), project_heads(key_weight, kv_heads),
            project_heads(value_weight, kv_heads)};
}
