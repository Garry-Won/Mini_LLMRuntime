#pragma once

#include "kv_cache.hpp"
#include "tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace attention_detail {

inline Tensor causal_gqa_suffix(const Tensor& query, const float* keys, const float* values,
                                std::size_t key_tokens, std::size_t kv_heads, std::size_t head_dim) {
    const auto& query_shape = query.shape();
    if (query_shape.size() != 3 || query_shape[0] > key_tokens || query_shape[2] != head_dim ||
        query_shape[1] % kv_heads != 0) {
        throw std::invalid_argument("GQA requires queries in the K/V suffix with matching head dimensions");
    }

    const std::size_t tokens = query_shape[0];
    const std::size_t query_heads = query_shape[1];
    const std::size_t query_start = key_tokens - tokens;

    const std::size_t group_size = query_heads / kv_heads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    const float* queries = query.data();
    std::vector<double> scores(key_tokens);
    std::vector<float> output(query.numel());

    for (std::size_t token = 0; token < tokens; ++token) {
        const std::size_t visible = query_start + token + 1;
        for (std::size_t head = 0; head < query_heads; ++head) {
            const std::size_t kv_head = head / group_size;
            const std::size_t query_offset = (token * query_heads + head) * head_dim;
            const float* query_row = queries + query_offset;

            // Each query sees the cache through its own position.
            double max_score = -std::numeric_limits<double>::infinity();
            for (std::size_t source = 0; source < visible; ++source) {
                const float* key_row = keys + (source * kv_heads + kv_head) * head_dim;
                double dot = 0.0;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(query_row[d]) * key_row[d];
                }
                scores[source] = dot * scale;
                max_score = std::max(max_score, scores[source]);
            }

            double weight_sum = 0.0;
            for (std::size_t source = 0; source < visible; ++source) {
                scores[source] = std::exp(scores[source] - max_score);
                weight_sum += scores[source];
            }

            float* output_row = output.data() + query_offset;
            for (std::size_t d = 0; d < head_dim; ++d) {
                double weighted_value = 0.0;
                for (std::size_t source = 0; source < visible; ++source) {
                    const std::size_t value_offset = (source * kv_heads + kv_head) * head_dim;
                    weighted_value += scores[source] * values[value_offset + d];
                }
                output_row[d] = static_cast<float>(weighted_value / weight_sum);
            }
        }
    }
    return Tensor(query_shape, std::move(output));
}

} // namespace attention_detail

inline Tensor causal_gqa(const Tensor& query, const Tensor& key, const Tensor& value) {
    const auto& key_shape = key.shape();
    if (query.shape().size() != 3 || key_shape.size() != 3 || value.shape() != key_shape) {
        throw std::invalid_argument("GQA requires three-dimensional tensors with matching K/V shapes");
    }
    if (query.shape()[0] != key_shape[0]) {
        throw std::invalid_argument("Full-sequence GQA requires equal query and key lengths");
    }
    return attention_detail::causal_gqa_suffix(
        query, key.data(), value.data(), key_shape[0], key_shape[1], key_shape[2]);
}

inline Tensor causal_gqa(const Tensor& query, const KVCache& cache) {
    return attention_detail::causal_gqa_suffix(
        query, cache.keys(), cache.values(), cache.size(), cache.kv_heads(), cache.head_dim());
}
