#pragma once

#include "tensor.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

class KVCache {
public:
    KVCache(std::size_t capacity, std::size_t kv_heads, std::size_t head_dim)
        : capacity_(capacity), kv_heads_(kv_heads), head_dim_(head_dim),
          keys_(element_count(capacity, kv_heads, head_dim)), values_(keys_.size()) {}

    std::size_t size() const { return size_; }
    std::size_t capacity() const { return capacity_; }
    std::size_t kv_heads() const { return kv_heads_; }
    std::size_t head_dim() const { return head_dim_; }
    const float* keys() const { return keys_.data(); }
    const float* values() const { return values_.data(); }

    // The incoming keys have already been rotated at their absolute positions.
    void append(const Tensor& key, const Tensor& value) {
        const auto& shape = key.shape();
        if (shape.size() != 3 || shape[1] != kv_heads_ || shape[2] != head_dim_ ||
            value.shape() != shape) {
            throw std::invalid_argument("KV Cache requires matching [tokens, kv_heads, head_dim] tensors");
        }
        if (shape[0] > capacity_ - size_) {
            throw std::length_error("KV Cache capacity exceeded");
        }

        const std::size_t offset = size_ * kv_heads_ * head_dim_;
        std::copy_n(key.data(), key.numel(), keys_.data() + offset);
        std::copy_n(value.data(), value.numel(), values_.data() + offset);
        size_ += shape[0];
    }

    void truncate(std::size_t length) {
        if (length > size_) {
            throw std::invalid_argument("KV Cache truncation cannot increase its length");
        }
        size_ = length;
    }

private:
    static std::size_t element_count(std::size_t capacity, std::size_t heads, std::size_t dim) {
        if (capacity == 0 || heads == 0 || dim == 0) {
            throw std::invalid_argument("KV Cache dimensions must be positive");
        }
        const auto max_size = std::numeric_limits<std::size_t>::max();
        if (heads > max_size / dim || capacity > max_size / (heads * dim)) {
            throw std::length_error("KV Cache element count overflows");
        }
        return capacity * heads * dim;
    }

    std::size_t capacity_;
    std::size_t kv_heads_;
    std::size_t head_dim_;
    std::size_t size_ = 0;
    std::vector<float> keys_;
    std::vector<float> values_;
};
