#pragma once

#include "attention.hpp"
#include "attention_output.hpp"
#include "feed_forward.hpp"
#include "kv_cache.hpp"
#include "qkv.hpp"
#include "rms_norm.hpp"
#include "rope.hpp"

#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

struct TransformerBlockConfig {
    std::size_t query_heads;
    std::size_t kv_heads;
    std::size_t head_dim;
    float rms_epsilon;
    double rope_theta;
};

struct TransformerBlockWeights {
    Tensor attention_norm;
    Tensor query;
    Tensor key;
    Tensor value;
    Tensor attention_out;
    Tensor ffn_norm;
    Tensor gate;
    Tensor up;
    Tensor down;
};

struct TransformerBlockOutput {
    Tensor after_attention;
    Tensor output;
};

namespace transformer_block_detail {

inline TransformerBlockOutput forward(const Tensor& input,
                                      const std::vector<std::size_t>& positions,
                                      const TransformerBlockWeights& weights,
                                      const TransformerBlockConfig& config, KVCache* cache) {
    Tensor after_attention = [&] {
        const Tensor normalized = rms_norm(input, weights.attention_norm, config.rms_epsilon);
        const QkvProjection qkv = project_qkv(normalized, weights.query, weights.key, weights.value,
                                              config.query_heads, config.kv_heads, config.head_dim);
        const Tensor query = rope(qkv.q, positions, config.rope_theta);
        const Tensor key = rope(qkv.k, positions, config.rope_theta);
        if (cache != nullptr) {
            cache->append(key, qkv.v);
            return attention_output(causal_gqa(query, *cache), weights.attention_out, input);
        }
        return attention_output(causal_gqa(query, key, qkv.v), weights.attention_out, input);
    }();

    const Tensor ffn = feed_forward(after_attention, weights.ffn_norm, weights.gate, weights.up,
                                    weights.down, config.rms_epsilon);
    std::vector<float> output(ffn.numel());
    for (std::size_t i = 0; i < output.size(); ++i) {
        output[i] = after_attention.data()[i] + ffn.data()[i];
    }
    return {std::move(after_attention), Tensor(input.shape(), std::move(output))};
}

} // namespace transformer_block_detail

inline TransformerBlockOutput transformer_block(const Tensor& input,
                                                const std::vector<std::size_t>& positions,
                                                const TransformerBlockWeights& weights,
                                                const TransformerBlockConfig& config) {
    return transformer_block_detail::forward(input, positions, weights, config, nullptr);
}

inline TransformerBlockOutput transformer_block_cached(const Tensor& input,
                                                       const TransformerBlockWeights& weights,
                                                       const TransformerBlockConfig& config,
                                                       KVCache& cache) {
    if (input.shape().size() != 2 || cache.kv_heads() != config.kv_heads ||
        cache.head_dim() != config.head_dim) {
        throw std::invalid_argument("Cached block requires [tokens, hidden] input and matching cache heads");
    }
    const std::size_t start = cache.size();
    const std::size_t tokens = input.shape()[0];
    if (tokens > cache.capacity() - start) {
        throw std::length_error("KV Cache capacity exceeded");
    }

    std::vector<std::size_t> positions(tokens);
    std::iota(positions.begin(), positions.end(), start);
    try {
        return transformer_block_detail::forward(input, positions, weights, config, &cache);
    } catch (...) {
        cache.truncate(start);
        throw;
    }
}
