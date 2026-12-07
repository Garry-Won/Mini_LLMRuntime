#pragma once

#include "model_cuda.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <vector>

namespace cuda_backend {

// One sequence's KV state. The cuBLAS handle must outlive this object and use the default stream.
class CachedModelCuda {
public:
    CachedModelCuda(cublasHandle_t handle, const ModelWeights& weights, TransformerBlockConfig config,
                    std::size_t capacity)
        : handle_(handle), capacity_(checked_capacity(weights, capacity)),
          vocab_(weights.token_embedding.shape()[0]), hidden_(weights.token_embedding.shape()[1]),
          embedding_(model_detail::upload(weights.token_embedding)),
          final_norm_(model_detail::upload(weights.final_norm)) {
        for (const auto& layer : weights.layers) {
            layers_.emplace_back(layer, config, hidden_);
            const auto& layout = layers_.back().layout;
            caches_.emplace_back(capacity_, layout.kv_width);
            max_intermediate_ = std::max(max_intermediate_, layout.intermediate);
        }
    }

    std::size_t size() const { return size_; }
    std::size_t layer_cache_size(std::size_t index) const { return caches_.at(index).size(); }

    Tensor forward(const std::vector<std::int32_t>& token_ids) {
        const auto tokens = token_ids.size();
        if (tokens == 0) {
            throw std::invalid_argument("CUDA cached forward requires at least one token");
        }
        if (tokens > capacity_ - size_) {
            throw std::length_error("CUDA model KV Cache capacity exceeded");
        }
        model_detail::validate_token_ids(token_ids, vocab_);

        const auto start = size_;
        const int token_count = static_cast<int>(tokens);
        const int hidden_width = static_cast<int>(hidden_);
        const auto& first_layer = layers_.front();
        GpuBuffer first(tokens * hidden_);
        GpuBuffer second(tokens * hidden_);
        GpuBuffer after_attention(tokens * hidden_);
        GpuBuffer* current = &first;
        GpuBuffer* next = &second;
        model_detail::embed_on_device(token_ids, hidden_, embedding_, *current);

        try {
            {
                auto layout = first_layer.layout;
                layout.intermediate = max_intermediate_;
                model_detail::BlockWorkspace workspace(layout, tokens, first_layer.config.query_heads,
                                                       start + tokens);
                for (std::size_t i = 0; i < layers_.size(); ++i) {
                    model_detail::run_device_block(handle_, *current, after_attention, *next,
                                                    tokens, start, layers_[i], workspace, &caches_[i], nullptr);
                    std::swap(current, next);
                }
            }
            model_detail::normalize(*current, final_norm_, *next, token_count, hidden_width,
                                    first_layer.config.rms_epsilon);
            GpuBuffer logits(tokens * vocab_);
            model_detail::project(handle_, token_count, hidden_width, static_cast<int>(vocab_),
                                  *next, embedding_, logits, "cached LM Head");
            Tensor result = model_detail::download(logits, {tokens, vocab_});
            size_ = start + tokens;
            return result;
        } catch (...) {
            // Failed appends only touch the uncommitted suffix.
            for (auto& cache : caches_) {
                cache.truncate(start);
            }
            throw;
        }
    }

private:
    static std::size_t checked_capacity(const ModelWeights& weights, std::size_t capacity) {
        const auto& shape = weights.token_embedding.shape();
        if (weights.layers.empty() || shape.size() != 2) {
            throw std::invalid_argument("CUDA cached model needs transformer layers and a rank-2 embedding");
        }
        model_detail::cuda_dimension(capacity);
        model_detail::cuda_dimension(shape[0]);
        model_detail::cuda_dimension(shape[1]);
        model_detail::require_shape(weights.final_norm, {shape[1]}, "final RMS");
        return capacity;
    }

    cublasHandle_t handle_;
    std::size_t capacity_;
    std::size_t vocab_;
    std::size_t hidden_;
    const GpuBuffer embedding_;
    const GpuBuffer final_norm_;
    std::deque<model_detail::DeviceBlockWeights> layers_;
    std::deque<model_detail::DeviceKvCache> caches_;
    std::size_t max_intermediate_ = 0;
    std::size_t size_ = 0;
};

}  // namespace cuda_backend
