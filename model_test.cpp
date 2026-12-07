#include "model.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

bool matches(const char* label, const Tensor& result, const std::vector<std::size_t>& shape,
             const std::vector<float>& expected) {
    if (result.shape() != shape || result.numel() != expected.size()) {
        std::cerr << label << " produced an unexpected shape\n";
        return false;
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (!(std::abs(result.data()[i] - expected[i]) <= 1e-6f)) {
            std::cerr << label << " at " << i << ": expected " << expected[i]
                      << ", got " << result.data()[i] << '\n';
            return false;
        }
    }
    return true;
}

TransformerBlockWeights hand_layer(Tensor value_weight) {
    return {
        Tensor({2}, {1, 1}),
        Tensor({4, 2}, std::vector<float>(8, 0.0f)),
        Tensor({2, 2}, {0, 0, 0, 0}),
        std::move(value_weight),
        Tensor({2, 4}, {1, 0, 0, 0, 0, 1, 0, 0}),
        Tensor({2}, {1, 1}),
        Tensor({1, 2}, {0, 0}),
        Tensor({1, 2}, {0, 0}),
        Tensor({2, 1}, {0, 0})
    };
}

Tensor sample_tensor(std::mt19937& rng, std::vector<std::size_t> shape,
                     float lower = -0.6f, float upper = 0.6f) {
    std::size_t count = 1;
    for (const std::size_t dim : shape) {
        count *= dim;
    }
    std::uniform_real_distribution<float> distribution(lower, upper);
    std::vector<float> values(count);
    for (float& value : values) {
        value = distribution(rng);
    }
    return Tensor(std::move(shape), std::move(values));
}

TransformerBlockWeights sample_layer(std::mt19937& rng) {
    return {
        sample_tensor(rng, {8}, 0.75f, 1.25f), // attention_norm
        sample_tensor(rng, {8, 8}),             // query
        sample_tensor(rng, {4, 8}),             // key
        sample_tensor(rng, {4, 8}),             // value
        sample_tensor(rng, {8, 8}),             // attention_out
        sample_tensor(rng, {8}, 0.75f, 1.25f), // ffn_norm
        sample_tensor(rng, {11, 8}),            // gate
        sample_tensor(rng, {11, 8}),            // up
        sample_tensor(rng, {8, 11})             // down
    };
}

void print_tensor(const std::string& name, const Tensor& tensor) {
    std::cout << name << ' ' << tensor.shape().size();
    for (const std::size_t dim : tensor.shape()) {
        std::cout << ' ' << dim;
    }
    for (std::size_t i = 0; i < tensor.numel(); ++i) {
        std::cout << ' ' << tensor.data()[i];
    }
    std::cout << '\n';
}

void dump_fixture() {
    std::mt19937 rng(20261201);
    const TransformerBlockConfig config{2, 1, 4, 1e-5f, 100000.0};
    const ModelWeights weights{
        sample_tensor(rng, {5, 8}),
        {sample_layer(rng), sample_layer(rng)},
        sample_tensor(rng, {8}, 0.75f, 1.25f)
    };
    const std::vector<std::int32_t> token_ids{3, 1, 3, 0};
    std::vector<Tensor> layer_outputs;
    const Tensor logits = model_logits(token_ids, weights, config, &layer_outputs);

    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    std::cout << "config " << config.query_heads << ' ' << config.kv_heads << ' '
              << config.head_dim << ' ' << config.rms_epsilon << ' ' << config.rope_theta << '\n';
    std::cout << "tokens";
    for (const std::int32_t token_id : token_ids) {
        std::cout << ' ' << token_id;
    }
    std::cout << '\n';
    print_tensor("embedding", weights.token_embedding);
    print_tensor("final_norm", weights.final_norm);
    for (std::size_t i = 0; i < weights.layers.size(); ++i) {
        const std::string prefix = "layer" + std::to_string(i) + ".";
        const TransformerBlockWeights& layer = weights.layers[i];
        print_tensor(prefix + "attention_norm", layer.attention_norm);
        print_tensor(prefix + "query", layer.query);
        print_tensor(prefix + "key", layer.key);
        print_tensor(prefix + "value", layer.value);
        print_tensor(prefix + "attention_out", layer.attention_out);
        print_tensor(prefix + "ffn_norm", layer.ffn_norm);
        print_tensor(prefix + "gate", layer.gate);
        print_tensor(prefix + "up", layer.up);
        print_tensor(prefix + "down", layer.down);
        print_tensor(prefix + "output", layer_outputs.at(i));
    }
    print_tensor("logits", logits);
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--dump-fixture") {
        dump_fixture();
        return 0;
    }
    if (argc != 1) {
        std::cerr << "usage: model_test [--dump-fixture]\n";
        return 1;
    }

    const TransformerBlockConfig config{2, 1, 2, 1.5f, 100000.0};
    const ModelWeights weights{
        Tensor({3, 2}, {1, 0, 0, 1, 1, 2}),
        {hand_layer(Tensor({2, 2}, {0, 4, 0, 0})),
         hand_layer(Tensor({2, 2}, {0, 0, 0, -8}))},
        Tensor({2}, {1, 2})
    };
    std::vector<Tensor> layer_outputs;
    const Tensor logits = model_logits({2}, weights, config, &layer_outputs);
    if (layer_outputs.size() != 2 ||
        !matches("first layer", layer_outputs[0], {1, 2}, {5, 2}) ||
        !matches("second layer", layer_outputs[1], {1, 2}, {5, -2}) ||
        !matches("tied logits", logits, {1, 3}, {1.25f, -1.0f, -0.75f}) ||
        !matches("logits without trace", model_logits({2}, weights, config),
                 {1, 3}, {1.25f, -1.0f, -0.75f})) {
        return 1;
    }

    try {
        static_cast<void>(model_logits({3}, weights, config));
        std::cerr << "model accepted an out-of-range token ID\n";
        return 1;
    } catch (const std::out_of_range&) {
    }

    std::cout << "two-layer model ok\n";
    return 0;
}
