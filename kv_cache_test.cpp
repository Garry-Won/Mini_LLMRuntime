#include "attention.hpp"
#include "embedding.hpp"
#include "kv_cache.hpp"
#include "model_loader.hpp"
#include "transformer_block.hpp"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const char* label) {
    if (!condition) {
        throw std::runtime_error(label);
    }
}

template <typename Error, typename Operation>
void expect_error(Operation operation, const char* label) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(label);
}

Tensor slice_rows(const Tensor& matrix, std::size_t start, std::size_t rows) {
    const auto width = matrix.shape()[1];
    const float* first = matrix.data() + start * width;
    return Tensor({rows, width}, std::vector<float>(first, first + rows * width));
}

void require_values(const Tensor& actual, const Tensor& expected, const char* label) {
    require(actual.shape() == expected.shape() &&
                std::equal(actual.data(), actual.data() + actual.numel(), expected.data()),
            label);
}

void test_attention_prefix() {
    KVCache cache(3, 2, 2);
    const Tensor key({2, 2, 2}, std::vector<float>(8, 0));
    const Tensor value({2, 2, 2}, {2, 4, 20, 40, 6, 8, 60, 80});
    const Tensor query({2, 4, 2}, std::vector<float>(16, 0));
    expect_error<std::invalid_argument>([&] { static_cast<void>(causal_gqa(query, cache)); },
                                       "attention accepted an empty cache");
    expect_error<std::invalid_argument>([&] { cache.append(key, query); },
                                       "cache accepted mismatched key and value shapes");
    require(cache.size() == 0, "a failed append changed the cache length");

    cache.append(key, value);
    require_values(causal_gqa(query, cache),
                   Tensor({2, 4, 2}, {2, 4, 2, 4, 20, 40, 20, 40, 4, 6, 4, 6, 40, 60, 40, 60}),
                   "prefill does not use a causal prefix for each query head");

    const Tensor next_key({1, 2, 2}, std::vector<float>(4, 0));
    const Tensor next_value({1, 2, 2}, {10, 12, 100, 120});
    const Tensor next_query({1, 4, 2}, std::vector<float>(8, 0));
    cache.append(next_key, next_value);
    require_values(causal_gqa(next_query, cache),
                   Tensor({1, 4, 2}, {6, 8, 6, 8, 60, 80, 60, 80}),
                   "decode does not see all three positions");
    expect_error<std::length_error>([&] { cache.append(next_key, next_value); },
                                    "cache accepted a token beyond its capacity");
    require(cache.size() == 3 && cache.values()[8] == 10, "overflow changed cached data");
}

Tensor verify_cached_block(const Tensor& input, const TransformerBlockWeights& weights,
                           const TransformerBlockConfig& config) {
    const auto tokens = input.shape()[0];
    std::vector<std::size_t> positions(tokens);
    std::iota(positions.begin(), positions.end(), std::size_t{0});
    const auto reference = transformer_block(input, positions, weights, config);
    const auto normalized = rms_norm(input, weights.attention_norm, config.rms_epsilon);
    const auto qkv = project_qkv(normalized, weights.query, weights.key, weights.value,
                                 config.query_heads, config.kv_heads, config.head_dim);
    const auto rotated_keys = rope(qkv.k, positions, config.rope_theta);

    KVCache cache(tokens + 1, config.kv_heads, config.head_dim);
    std::vector<float> output;
    output.reserve(input.numel());
    for (std::size_t start = 0; start < tokens;) {
        const std::size_t chunk = start == 0 ? 2 : 1;
        const auto result = transformer_block_cached(slice_rows(input, start, chunk), weights, config, cache);
        require_values(result.after_attention, slice_rows(reference.after_attention, start, chunk),
                       "cached attention residual differs from full recomputation");
        require_values(result.output, slice_rows(reference.output, start, chunk),
                       "cached layer output differs from full recomputation");
        output.insert(output.end(), result.output.data(), result.output.data() + result.output.numel());
        start += chunk;
        require(cache.size() == start, "unexpected cache length");

        const auto cached_elements = start * config.kv_heads * config.head_dim;
        require(std::equal(cache.keys(), cache.keys() + cached_elements, rotated_keys.data()),
                "cached keys differ from keys rotated at their sequence positions");
        require(std::equal(cache.values(), cache.values() + cached_elements, qkv.v.data()),
                "cached values differ from the original V projection");
    }
    return Tensor(input.shape(), std::move(output));
}

void test_cached_block() {
    const TransformerBlockConfig config{2, 1, 2, 1e-5f, 10000.0};
    const Tensor norm({4}, {1, 1, 1, 1});
    const Tensor mixing({4, 4}, {1, 0, 0, -1, 0, 1, 0, 1, -1, 0, 1, 0, 1, 0, 0, 1});
    const Tensor reduced({2, 4}, {1, 0, -1, 0, 0, 1, 0, -1});
    const TransformerBlockWeights weights{
        norm, mixing, reduced, reduced, mixing, norm, reduced, reduced,
        Tensor({4, 2}, {0, 1, 0, 2, -1, 0, 0, -1})
    };
    const Tensor input({4, 4}, {1, 2, 3, 4, 2, 1, 3, -1, 1, -2, 0, 2, 3, 4, -2, 1});
    static_cast<void>(verify_cached_block(input, weights, config));

    KVCache cache(3, 1, 2);
    static_cast<void>(transformer_block_cached(slice_rows(input, 0, 2), weights, config, cache));
    auto invalid_weights = weights;
    invalid_weights.down = Tensor({1, 1}, {1});
    const auto next = slice_rows(input, 2, 1);
    expect_error<std::invalid_argument>(
        [&] { static_cast<void>(transformer_block_cached(next, invalid_weights, config, cache)); },
        "invalid feed-forward weight was accepted");
    require(cache.size() == 2, "failed forward did not restore the cache length");
    const auto retried = transformer_block_cached(next, weights, config, cache);
    const auto reference = transformer_block(slice_rows(input, 0, 3), {0, 1, 2}, weights, config);
    require_values(retried.output, slice_rows(reference.output, 2, 1), "retry after rollback failed");
    expect_error<std::length_error>(
        [&] { static_cast<void>(transformer_block_cached(next, weights, config, cache)); },
        "cached block accepted a token beyond its capacity");
}

void real_model_layer(const std::filesystem::path& directory) {
    const auto model = load_model(directory);
    const auto input = embedding({42, 314, 1592, 2718, 0}, model.weights.token_embedding);
    const auto cached = verify_cached_block(input, model.weights.layers.at(0), model.config);
    std::cout << "layer.0 " << cached.shape()[0] << ' ' << cached.shape()[1]
              << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (std::size_t i = 0; i < cached.numel(); ++i) {
        std::cout << ' ' << cached.data()[i];
    }
    std::cout << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--real-model") {
            real_model_layer(argv[2]);
        } else if (argc == 1) {
            test_attention_prefix();
            test_cached_block();
            std::cout << "single-layer KV Cache ok\n";
        } else {
            throw std::runtime_error("Usage: kv_cache_test [--real-model model_directory]");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
