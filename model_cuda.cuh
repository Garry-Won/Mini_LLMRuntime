#pragma once

#include "attention_cuda.cuh"
#include "linear_cuda.cuh"
#include "model.hpp"
#include "rms_norm_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cuda_backend {
namespace model_detail {

constexpr int threads = 128;

inline int cuda_dimension(std::size_t value) {
    if (value == 0 || value > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("CUDA dimensions must fit in a positive int");
    }
    return static_cast<int>(value);
}

inline void require_shape(const Tensor& tensor, std::initializer_list<std::size_t> shape,
                          const char* name) {
    const auto& actual = tensor.shape();
    if (!std::equal(actual.begin(), actual.end(), shape.begin(), shape.end())) {
        throw std::invalid_argument(std::string("Unexpected CUDA tensor shape for ") + name);
    }
}

inline GpuBuffer upload(const Tensor& tensor) {
    return GpuBuffer(tensor.data(), tensor.numel());
}

inline Tensor download(const GpuBuffer& buffer, std::initializer_list<std::size_t> shape) {
    std::size_t count = 1;
    for (const std::size_t size : shape) {
        count *= size;
    }
    std::vector<float> values(count);
    buffer.copy_to_host(values.data(), values.size());
    return Tensor(shape, std::move(values));
}

inline void record(std::vector<Tensor>* trace, const GpuBuffer& buffer,
                   std::initializer_list<std::size_t> shape) {
    if (trace != nullptr) {
        trace->push_back(download(buffer, shape));
    }
}

inline void project(cublasHandle_t handle, int tokens, int input_width, int output_width,
                    const GpuBuffer& input, const GpuBuffer& weight, GpuBuffer& output,
                    const char* name) {
    const cublasStatus_t status = linear_cuda(handle, tokens, input_width, output_width,
                                              input, weight, output);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(name) + ": " + cublasGetStatusName(status));
    }
}

inline void normalize(const GpuBuffer& input, const GpuBuffer& weight, GpuBuffer& output,
                      int tokens, int hidden, float epsilon) {
    const int blocks = (tokens - 1) / threads + 1;
    rms_norm_rows<<<blocks, threads>>>(input.data(), weight.data(), output.data(),
                                      tokens, hidden, epsilon);
    check_cuda(cudaGetLastError(), "launch RMSNorm");
}

static __global__ void add_residual(const float* residual, const float* update, float* output,
                                    std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        output[i] = residual[i] + update[i];
    }
}

static __global__ void swiglu(float* gate, const float* up, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float value = gate[i];
        const float exp_neg_abs = expf(-fabsf(value));
        const float sigmoid = (value >= 0.0f ? 1.0f : exp_neg_abs) / (1.0f + exp_neg_abs);
        gate[i] = (value * sigmoid) * up[i];
    }
}

inline unsigned int element_blocks(std::size_t count) {
    return static_cast<unsigned int>(cuda_dimension((count - 1) / threads + 1));
}

struct BlockLayout {
    std::size_t hidden;
    std::size_t query_width;
    std::size_t kv_width;
    std::size_t intermediate;
};

inline BlockLayout block_layout(const TransformerBlockWeights& weights,
                                const TransformerBlockConfig& config, std::size_t hidden) {
    cuda_dimension(hidden);
    const int query_heads = cuda_dimension(config.query_heads);
    const int kv_heads = cuda_dimension(config.kv_heads);
    const int head_dim = cuda_dimension(config.head_dim);
    if (query_heads % kv_heads != 0 || head_dim % 2 != 0 ||
        !std::isfinite(config.rms_epsilon) || config.rms_epsilon <= 0.0f ||
        !std::isfinite(config.rope_theta) || config.rope_theta < 1.0) {
        throw std::invalid_argument("Invalid CUDA transformer configuration");
    }
    const std::size_t query_width = config.query_heads * config.head_dim;
    const std::size_t kv_width = config.kv_heads * config.head_dim;
    cuda_dimension(query_width);

    if (weights.gate.shape().size() != 2) {
        throw std::invalid_argument("CUDA gate weights must be a matrix");
    }
    const std::size_t intermediate = weights.gate.shape()[0];
    cuda_dimension(intermediate);
    require_shape(weights.attention_norm, {hidden}, "attention norm");
    require_shape(weights.query, {query_width, hidden}, "Q");
    require_shape(weights.key, {kv_width, hidden}, "K");
    require_shape(weights.value, {kv_width, hidden}, "V");
    require_shape(weights.attention_out, {hidden, query_width}, "attention output");
    require_shape(weights.ffn_norm, {hidden}, "FFN norm");
    require_shape(weights.gate, {intermediate, hidden}, "gate");
    require_shape(weights.up, {intermediate, hidden}, "up");
    require_shape(weights.down, {hidden, intermediate}, "down");
    return {hidden, query_width, kv_width, intermediate};
}

struct DeviceBlockWeights {
    DeviceBlockWeights(const TransformerBlockWeights& weights, const TransformerBlockConfig& cfg,
                       std::size_t hidden)
        : config(cfg), layout(block_layout(weights, cfg, hidden)),
          attention_norm(upload(weights.attention_norm)), query(upload(weights.query)),
          key(upload(weights.key)), value(upload(weights.value)),
          attention_out(upload(weights.attention_out)), ffn_norm(upload(weights.ffn_norm)),
          gate(upload(weights.gate)), up(upload(weights.up)), down(upload(weights.down)) {}

    const TransformerBlockConfig config;
    const BlockLayout layout;
    const GpuBuffer attention_norm;
    const GpuBuffer query;
    const GpuBuffer key;
    const GpuBuffer value;
    const GpuBuffer attention_out;
    const GpuBuffer ffn_norm;
    const GpuBuffer gate;
    const GpuBuffer up;
    const GpuBuffer down;
};

inline std::size_t score_count(std::size_t tokens, std::size_t query_heads, std::size_t key_tokens) {
    const std::size_t rows = tokens * query_heads;
    if (rows > std::numeric_limits<std::size_t>::max() / key_tokens) {
        throw std::length_error("CUDA attention scratch size overflows");
    }
    return rows * key_tokens;
}

struct BlockWorkspace {
    BlockWorkspace(const BlockLayout& layout, std::size_t tokens, std::size_t query_heads,
                   std::size_t key_tokens)
        : normalized(tokens * layout.hidden), projected(tokens * layout.hidden),
          query(tokens * layout.query_width), key(tokens * layout.kv_width),
          value(tokens * layout.kv_width), context(tokens * layout.query_width),
          scores(score_count(tokens, query_heads, key_tokens)), gate(tokens * layout.intermediate),
          up(tokens * layout.intermediate) {}

    GpuBuffer normalized;
    GpuBuffer projected;
    GpuBuffer query;
    GpuBuffer key;
    GpuBuffer value;
    GpuBuffer context;
    GpuBuffer scores;
    GpuBuffer gate;
    GpuBuffer up;
};

class DeviceKvCache {
public:
    DeviceKvCache(std::size_t capacity, std::size_t width)
        : width_(width), key_(capacity * width), value_(capacity * width) {}

    void append(const GpuBuffer& key, const GpuBuffer& value, std::size_t tokens) {
        const auto offset = size_ * width_;
        const auto count = tokens * width_;
        if (count > key_.capacity() - offset || count > key.capacity() || count > value.capacity()) {
            throw std::length_error("Append exceeds CUDA KV buffer capacity");
        }
        const auto bytes = count * sizeof(float);
        check_cuda(cudaMemcpy(key_.data() + offset, key.data(), bytes, cudaMemcpyDeviceToDevice),
                   "append K to CUDA cache");
        check_cuda(cudaMemcpy(value_.data() + offset, value.data(), bytes, cudaMemcpyDeviceToDevice),
                   "append V to CUDA cache");
        size_ += tokens;
    }

    const float* key() const { return key_.data(); }
    const float* value() const { return value_.data(); }
    std::size_t size() const { return size_; }
    void truncate(std::size_t size) noexcept { size_ = size; }

private:
    std::size_t width_;
    GpuBuffer key_;
    GpuBuffer value_;
    std::size_t size_ = 0;
};

inline void run_device_block(cublasHandle_t handle, const GpuBuffer& input, GpuBuffer& after_attention,
                             GpuBuffer& output, std::size_t tokens, std::size_t position_start,
                             const DeviceBlockWeights& weights, BlockWorkspace& workspace,
                             DeviceKvCache* cache, std::vector<Tensor>* trace) {
    const auto& config = weights.config;
    const auto& layout = weights.layout;
    const auto hidden = layout.hidden;
    const auto intermediate = layout.intermediate;
    const int token_count = static_cast<int>(tokens);
    const int hidden_width = static_cast<int>(hidden);
    const int query_width = static_cast<int>(layout.query_width);
    const int kv_width = static_cast<int>(layout.kv_width);
    const int ff_width = static_cast<int>(intermediate);
    const int query_heads = static_cast<int>(config.query_heads);
    const int kv_heads = static_cast<int>(config.kv_heads);
    const int head_dim = static_cast<int>(config.head_dim);
    auto& [normalized, projected, query, key, value, context, scores, gate, up] = workspace;

    normalize(input, weights.attention_norm, normalized, token_count, hidden_width, config.rms_epsilon);
    record(trace, normalized, {tokens, hidden});
    project(handle, token_count, hidden_width, query_width, normalized, weights.query, query, "Q projection");
    project(handle, token_count, hidden_width, kv_width, normalized, weights.key, key, "K projection");
    project(handle, token_count, hidden_width, kv_width, normalized, weights.value, value, "V projection");
    launch_rope(query.data(), token_count, query_heads, head_dim, position_start, config.rope_theta);
    launch_rope(key.data(), token_count, kv_heads, head_dim, position_start, config.rope_theta);
    record(trace, query, {tokens, config.query_heads, config.head_dim});
    record(trace, key, {tokens, config.kv_heads, config.head_dim});
    record(trace, value, {tokens, config.kv_heads, config.head_dim});

    const int previous_tokens = cache != nullptr ? static_cast<int>(cache->size()) : 0;
    if (cache != nullptr) {
        cache->append(key, value, tokens);
    }
    launch_causal_gqa_cached(query.data(), cache != nullptr ? cache->key() : key.data(),
                             cache != nullptr ? cache->value() : value.data(),
                             scores.data(), context.data(), token_count, previous_tokens,
                             query_heads, kv_heads, head_dim);
    record(trace, context, {tokens, config.query_heads, config.head_dim});
    project(handle, token_count, query_width, hidden_width, context, weights.attention_out, projected,
            "attention output projection");
    const std::size_t hidden_count = tokens * hidden;
    const unsigned int hidden_blocks = element_blocks(hidden_count);
    add_residual<<<hidden_blocks, threads>>>(input.data(), projected.data(), after_attention.data(), hidden_count);
    check_cuda(cudaGetLastError(), "launch attention residual");

    normalize(after_attention, weights.ffn_norm, normalized, token_count, hidden_width, config.rms_epsilon);
    record(trace, normalized, {tokens, hidden});
    project(handle, token_count, hidden_width, ff_width, normalized, weights.gate, gate, "gate projection");
    project(handle, token_count, hidden_width, ff_width, normalized, weights.up, up, "up projection");
    const std::size_t ff_count = tokens * intermediate;
    swiglu<<<element_blocks(ff_count), threads>>>(gate.data(), up.data(), ff_count);
    check_cuda(cudaGetLastError(), "launch SwiGLU");
    record(trace, gate, {tokens, intermediate});
    project(handle, token_count, ff_width, hidden_width, gate, weights.down, projected, "down projection");
    add_residual<<<hidden_blocks, threads>>>(after_attention.data(), projected.data(), output.data(), hidden_count);
    check_cuda(cudaGetLastError(), "launch FFN residual");
}

inline void run_block(cublasHandle_t handle, const GpuBuffer& input, GpuBuffer& after_attention,
                      GpuBuffer& output, std::size_t tokens, std::size_t hidden,
                      std::size_t position_start, const TransformerBlockWeights& weights,
                      const TransformerBlockConfig& config, std::vector<Tensor>* trace) {
    cuda_dimension(tokens);
    if (position_start > std::numeric_limits<std::size_t>::max() - (tokens - 1)) {
        throw std::invalid_argument("CUDA position range overflows");
    }
    const DeviceBlockWeights device_weights(weights, config, hidden);
    BlockWorkspace workspace(device_weights.layout, tokens, config.query_heads, tokens);
    run_device_block(handle, input, after_attention, output, tokens, position_start,
                     device_weights, workspace, nullptr, trace);
}

inline void validate_token_ids(const std::vector<std::int32_t>& token_ids, std::size_t vocab) {
    for (const auto token_id : token_ids) {
        if (token_id < 0 || static_cast<std::size_t>(token_id) >= vocab) {
            throw std::out_of_range("Embedding token ID is out of bounds");
        }
    }
}

inline void embed_on_device(const std::vector<std::int32_t>& token_ids, std::size_t hidden,
                            const GpuBuffer& embedding, GpuBuffer& output) {
    for (std::size_t row = 0; row < token_ids.size(); ++row) {
        const auto token = static_cast<std::size_t>(token_ids[row]);
        check_cuda(cudaMemcpy(output.data() + row * hidden, embedding.data() + token * hidden,
                              hidden * sizeof(float), cudaMemcpyDeviceToDevice), "copy GPU embedding row");
    }
}

}  // namespace model_detail

// Use the default CUDA stream and a cuBLAS handle in host pointer mode.
// Trace order: attention RMS, rotated Q, rotated K, V, GQA context, FFN RMS, SwiGLU.
inline TransformerBlockOutput transformer_block_cuda(
    cublasHandle_t handle, const Tensor& input, std::size_t position_start,
    const TransformerBlockWeights& weights, const TransformerBlockConfig& config,
    std::vector<Tensor>* trace = nullptr) {
    if (input.shape().size() != 2) {
        throw std::invalid_argument("CUDA transformer block requires [tokens, hidden] input");
    }
    const std::size_t tokens = input.shape()[0];
    const std::size_t hidden = input.shape()[1];
    const auto d_input = model_detail::upload(input);
    GpuBuffer after_attention(input.numel());
    GpuBuffer output(input.numel());
    std::vector<Tensor> collected;
    model_detail::run_block(handle, d_input, after_attention, output, tokens, hidden, position_start,
                            weights, config, trace != nullptr ? &collected : nullptr);
    TransformerBlockOutput result{model_detail::download(after_attention, {tokens, hidden}),
                                  model_detail::download(output, {tokens, hidden})};
    if (trace != nullptr) {
        *trace = std::move(collected);
    }
    return result;
}

inline Tensor model_logits_cuda(cublasHandle_t handle, const std::vector<std::int32_t>& token_ids,
                                const ModelWeights& weights, const TransformerBlockConfig& config,
                                std::vector<Tensor>* layer_outputs = nullptr) {
    if (weights.layers.empty() || weights.token_embedding.shape().size() != 2) {
        throw std::invalid_argument("CUDA forward needs transformer layers and a rank-2 embedding");
    }
    const auto& shape = weights.token_embedding.shape();
    const std::size_t vocab = shape[0];
    const std::size_t hidden = shape[1];
    const std::size_t tokens = token_ids.size();
    const int token_count = model_detail::cuda_dimension(tokens);
    const int vocab_size = model_detail::cuda_dimension(vocab);
    const int hidden_width = model_detail::cuda_dimension(hidden);
    model_detail::require_shape(weights.final_norm, {hidden}, "final RMS");
    model_detail::validate_token_ids(token_ids, vocab);

    const auto embedding = model_detail::upload(weights.token_embedding);
    const auto final_norm = model_detail::upload(weights.final_norm);
    GpuBuffer first(tokens * hidden);
    GpuBuffer second(tokens * hidden);
    GpuBuffer after_attention(tokens * hidden);
    GpuBuffer* current = &first;
    GpuBuffer* next = &second;
    model_detail::embed_on_device(token_ids, hidden, embedding, *current);

    std::vector<Tensor> collected;
    for (const auto& layer : weights.layers) {
        model_detail::run_block(handle, *current, after_attention, *next, tokens, hidden, 0,
                                layer, config, nullptr);
        std::swap(current, next);
        model_detail::record(layer_outputs != nullptr ? &collected : nullptr, *current, {tokens, hidden});
    }
    model_detail::normalize(*current, final_norm, *next, token_count, hidden_width, config.rms_epsilon);
    GpuBuffer logits(tokens * vocab);
    model_detail::project(handle, token_count, hidden_width, vocab_size, *next, embedding, logits, "LM Head");
    Tensor result = model_detail::download(logits, {tokens, vocab});
    if (layer_outputs != nullptr) {
        *layer_outputs = std::move(collected);
    }
    return result;
}

}  // namespace cuda_backend
