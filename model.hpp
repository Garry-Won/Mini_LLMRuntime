#pragma once

#include "embedding.hpp"
#include "kv_cache.hpp"
#include "linear.hpp"
#include "rms_norm.hpp"
#include "transformer_block.hpp"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

struct ModelWeights {
    Tensor token_embedding;
    std::vector<TransformerBlockWeights> layers;
    Tensor final_norm;
};

inline Tensor model_logits(const std::vector<std::int32_t>& token_ids,
                           const ModelWeights& weights, const TransformerBlockConfig& config,
                           std::vector<Tensor>* layer_outputs = nullptr) {
    if (weights.layers.empty()) {
        throw std::invalid_argument("Model requires at least one transformer block");
    }

    Tensor hidden = embedding(token_ids, weights.token_embedding);
    std::vector<std::size_t> positions(token_ids.size());
    std::iota(positions.begin(), positions.end(), std::size_t{0});

    std::vector<Tensor> collected;
    if (layer_outputs != nullptr) {
        collected.reserve(weights.layers.size());
    }
    for (const TransformerBlockWeights& layer : weights.layers) {
        hidden = transformer_block(hidden, positions, layer, config).output;
        if (layer_outputs != nullptr) {
            collected.push_back(hidden);
        }
    }

    const Tensor normalized = rms_norm(hidden, weights.final_norm, config.rms_epsilon);
    Tensor logits = linear(normalized, weights.token_embedding);
    if (layer_outputs != nullptr) {
        *layer_outputs = std::move(collected);
    }
    return logits;
}

// One sequence's mutable state. The weights must outlive the cache.
class CachedModel {
public:
    CachedModel(const ModelWeights& weights, TransformerBlockConfig config, std::size_t capacity)
        : weights_(weights), config_(config), capacity_(capacity) {
        if (weights.layers.empty() || capacity == 0) {
            throw std::invalid_argument("Cached model requires at least one layer and one position");
        }
        layers_.reserve(weights.layers.size());
        for (std::size_t i = 0; i < weights.layers.size(); ++i) {
            layers_.emplace_back(capacity, config.kv_heads, config.head_dim);
        }
    }

    CachedModel(const ModelWeights&&, TransformerBlockConfig, std::size_t) = delete;
    CachedModel(const CachedModel&) = delete;
    CachedModel& operator=(const CachedModel&) = delete;

    std::size_t size() const { return size_; }
    const KVCache& layer_cache(std::size_t index) const { return layers_.at(index); }

    Tensor forward(const std::vector<std::int32_t>& token_ids) {
        if (token_ids.empty()) {
            throw std::invalid_argument("Cached forward requires at least one token");
        }
        if (token_ids.size() > capacity_ - size_) {
            throw std::length_error("Model KV Cache capacity exceeded");
        }

        Tensor hidden = embedding(token_ids, weights_.token_embedding);
        try {
            for (std::size_t i = 0; i < layers_.size(); ++i) {
                hidden = transformer_block_cached(hidden, weights_.layers.at(i), config_, layers_[i]).output;
            }

            const Tensor normalized = rms_norm(hidden, weights_.final_norm, config_.rms_epsilon);
            Tensor logits = linear(normalized, weights_.token_embedding);
            size_ += token_ids.size();
            return logits;
        } catch (...) {
            for (auto& layer : layers_) {
                layer.truncate(size_);
            }
            throw;
        }
    }

private:
    const ModelWeights& weights_;
    TransformerBlockConfig config_;
    std::size_t capacity_;
    std::size_t size_ = 0;
    std::vector<KVCache> layers_;
};
