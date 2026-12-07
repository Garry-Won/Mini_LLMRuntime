#pragma once

#include "gpu_buffer.cuh"
#include "softmax_cuda.cuh"

#include <cmath>
#include <cstddef>

namespace cuda_backend {
namespace attention_cuda_detail {

static __global__ void rotate_pairs(float* values, int tokens, int heads, int head_dim,
                                    std::size_t position_start, double theta) {
    const int half_dim = head_dim / 2;
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= static_cast<std::size_t>(tokens) * heads * half_dim) {
        return;
    }

    const std::size_t token_head = index / half_dim;
    const int pair = static_cast<int>(index % half_dim);
    const std::size_t position = position_start + token_head / heads;
    const std::size_t first = token_head * head_dim + pair;
    const std::size_t second = first + half_dim;
    const double frequency = pow(theta, -2.0 * pair / head_dim);
    const double angle = static_cast<double>(position) * frequency;
    const double cosine = cos(angle);
    const double sine = sin(angle);
    const double a = values[first];
    const double b = values[second];
    values[first] = static_cast<float>(a * cosine - b * sine);
    values[second] = static_cast<float>(a * sine + b * cosine);
}

static __global__ void attend_to_prefix(const float* queries, const float* keys, const float* values,
                                        float* scores, float* context, int tokens, int previous_tokens,
                                        int query_heads, int kv_heads, int head_dim, double scale) {
    const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= static_cast<std::size_t>(tokens) * query_heads) {
        return;
    }

    const int token = static_cast<int>(row / query_heads);
    const int head = static_cast<int>(row % query_heads);
    const int kv_head = head / (query_heads / kv_heads);
    const int visible = previous_tokens + token + 1;
    const std::size_t kv_stride = static_cast<std::size_t>(kv_heads) * head_dim;
    const std::size_t kv_offset = static_cast<std::size_t>(kv_head) * head_dim;
    const float* query_row = queries + row * head_dim;
    float* score_row = scores + row * (previous_tokens + tokens);

    for (int source = 0; source < visible; ++source) {
        const float* key_row = keys + source * kv_stride + kv_offset;
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d) {
            dot += static_cast<double>(query_row[d]) * key_row[d];
        }
        score_row[source] = static_cast<float>(dot * scale);
    }
    stable_softmax_row(score_row, score_row, visible);

    float* output_row = context + row * head_dim;
    for (int d = 0; d < head_dim; ++d) {
        double weighted_sum = 0.0;
        for (int source = 0; source < visible; ++source) {
            weighted_sum += static_cast<double>(score_row[source]) *
                            values[source * kv_stride + kv_offset + d];
        }
        output_row[d] = static_cast<float>(weighted_sum);
    }
}

}  // namespace attention_cuda_detail

// Rotate packed [tokens, heads, head_dim] rows in place using split-half pairs.
inline void launch_rope(float* values, int tokens, int heads, int head_dim,
                        std::size_t position_start, double theta) {
    constexpr int threads = 128;
    const std::size_t pairs = static_cast<std::size_t>(tokens) * heads * (head_dim / 2);
    const auto blocks = static_cast<unsigned int>((pairs + threads - 1) / threads);
    attention_cuda_detail::rotate_pairs<<<blocks, threads>>>(values, tokens, heads, head_dim,
                                                              position_start, theta);
    check_cuda(cudaGetLastError(), "launch RoPE");
}

// Q holds the current tokens. K/V and each scratch row span history plus the current tokens.
inline void launch_causal_gqa_cached(const float* query, const float* key, const float* value,
                                     float* scores, float* context, int tokens, int previous_tokens,
                                     int query_heads, int kv_heads, int head_dim) {
    constexpr int threads = 128;
    const std::size_t rows = static_cast<std::size_t>(tokens) * query_heads;
    const auto blocks = static_cast<unsigned int>((rows + threads - 1) / threads);
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    attention_cuda_detail::attend_to_prefix<<<blocks, threads>>>(query, key, value, scores, context,
                                                                 tokens, previous_tokens, query_heads,
                                                                 kv_heads, head_dim, scale);
    check_cuda(cudaGetLastError(), "launch causal GQA");
}

inline void launch_causal_gqa(const float* query, const float* key, const float* value, float* scores,
                              float* context, int tokens, int query_heads, int kv_heads, int head_dim) {
    launch_causal_gqa_cached(query, key, value, scores, context, tokens, 0, query_heads, kv_heads, head_dim);
}

}  // namespace cuda_backend
