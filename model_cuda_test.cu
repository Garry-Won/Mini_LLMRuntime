#include "cached_model_cuda.cuh"
#include "generation_cuda.cuh"
#include "model_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

bool check_status(cublasStatus_t status, const char* operation) {
    if (status == CUBLAS_STATUS_SUCCESS) {
        return true;
    }
    std::cerr << operation << ": " << cublasGetStatusName(status) << '\n';
    return false;
}

bool matches(std::string_view label, const Tensor& actual, const Tensor& expected) {
    if (actual.shape() != expected.shape()) {
        std::cerr << label << " shape mismatch\n";
        return false;
    }

    constexpr float atol = 1e-5f;
    constexpr float rtol = 1e-5f;
    float max_abs_error = 0.0f;
    for (std::size_t i = 0; i < actual.numel(); ++i) {
        const float value = actual.data()[i];
        const float reference = expected.data()[i];
        const float error = std::abs(value - reference);
        if (!std::isfinite(value) || !std::isfinite(reference) ||
            error > atol + rtol * std::abs(reference)) {
            std::cerr << label << " first mismatch at flat index " << i << ": expected "
                      << reference << ", got " << value << '\n';
            return false;
        }
        max_abs_error = std::max(max_abs_error, error);
    }
    std::cout << label << " [";
    for (std::size_t i = 0; i < actual.shape().size(); ++i) {
        if (i != 0) {
            std::cout << ',';
        }
        std::cout << actual.shape()[i];
    }
    std::cout << "] PASS, max_abs_error=" << max_abs_error << '\n';
    return true;
}

bool check_hand_block(cublasHandle_t handle) {
    const TransformerBlockConfig config{2, 1, 2, 1.5f, 100000.0};
    const TransformerBlockWeights weights{
        Tensor({2}, {1, 1}),
        Tensor({4, 2}, {1, 0, 0, 1, 1, 0, 0, 1}),
        Tensor({2, 2}, {1, 0, 0, 1}),
        Tensor({2, 2}, {0, 2, -1, 0}),
        Tensor({2, 4}, {1, 0, 1, 0, 0, 1, 0, -1}),
        Tensor({2}, {1, 2}),
        Tensor({1, 2}, {0, 1}),
        Tensor({1, 2}, {0, 2}),
        Tensor({2, 1}, {2, -1})
    };
    const Tensor input({1, 2}, {1, 2});
    const TransformerBlockOutput result = cuda_backend::transformer_block_cuda(handle, input, 0, weights, config);
    return matches("hand block attention residual", result.after_attention, Tensor({1, 2}, {5, 2})) &&
           matches("hand block FFN residual", result.output, Tensor({1, 2}, {7.92423431f, 0.53788284f}));
}

Tensor sample_tensor(std::mt19937& rng, std::vector<std::size_t> shape,
                     float lower = -0.35f, float upper = 0.35f) {
    const std::size_t count = std::accumulate(
        shape.begin(), shape.end(), std::size_t{1}, [](std::size_t a, std::size_t b) { return a * b; });
    std::uniform_real_distribution<float> distribution(lower, upper);
    std::vector<float> values(count);
    for (float& value : values) {
        value = distribution(rng);
    }
    return Tensor(std::move(shape), std::move(values));
}

TransformerBlockWeights sample_layer(std::mt19937& rng, const TransformerBlockConfig& config) {
    const std::size_t hidden = config.query_heads * config.head_dim;
    const std::size_t kv_width = config.kv_heads * config.head_dim;
    constexpr std::size_t ffn_width = 11;
    return {
        sample_tensor(rng, {hidden}, 0.75f, 1.25f), // attention_norm
        sample_tensor(rng, {hidden, hidden}),      // query
        sample_tensor(rng, {kv_width, hidden}),    // key
        sample_tensor(rng, {kv_width, hidden}),    // value
        sample_tensor(rng, {hidden, hidden}),      // attention_out
        sample_tensor(rng, {hidden}, 0.75f, 1.25f), // ffn_norm
        sample_tensor(rng, {ffn_width, hidden}),   // gate
        sample_tensor(rng, {ffn_width, hidden}),   // up
        sample_tensor(rng, {hidden, ffn_width})    // down
    };
}

struct Fixture {
    TransformerBlockConfig config;
    ModelWeights weights;
    std::vector<std::int32_t> token_ids;
};

Fixture make_fixture() {
    std::mt19937 rng(20261201);
    const TransformerBlockConfig config{4, 2, 4, 1e-5f, 100000.0};
    const std::size_t hidden = config.query_heads * config.head_dim;
    return {config,
            {sample_tensor(rng, {7, hidden}),
             {sample_layer(rng, config), sample_layer(rng, config)},
             sample_tensor(rng, {hidden}, 0.75f, 1.25f)},
            {3, 1, 3, 0}};
}

bool check_grouped_block(cublasHandle_t handle, const Fixture& fixture) {
    const TransformerBlockConfig& config = fixture.config;
    const TransformerBlockWeights& weights = fixture.weights.layers[0];
    const Tensor input = embedding(fixture.token_ids, fixture.weights.token_embedding);
    constexpr std::size_t position_start = 17;
    std::vector<std::size_t> positions(fixture.token_ids.size());
    std::iota(positions.begin(), positions.end(), position_start);

    std::vector<Tensor> trace;
    const TransformerBlockOutput result =
        cuda_backend::transformer_block_cuda(handle, input, position_start, weights, config, &trace);
    if (trace.size() != 7) {
        std::cerr << "grouped block expected 7 intermediate tensors, got " << trace.size() << '\n';
        return false;
    }

    const Tensor normalized = rms_norm(input, weights.attention_norm, config.rms_epsilon);
    const QkvProjection qkv = project_qkv(normalized, weights.query, weights.key, weights.value,
                                          config.query_heads, config.kv_heads, config.head_dim);
    const Tensor query = rope(qkv.q, positions, config.rope_theta);
    const Tensor key = rope(qkv.k, positions, config.rope_theta);
    const Tensor attended = causal_gqa(query, key, qkv.v);
    const Tensor after_attention = attention_output(attended, weights.attention_out, input);
    if (!matches("block attention RMSNorm", trace[0], normalized) ||
        !matches("block rotated Q", trace[1], query) ||
        !matches("block rotated K", trace[2], key) ||
        !matches("block V", trace[3], qkv.v) ||
        !matches("block causal GQA", trace[4], attended) ||
        !matches("block attention residual", result.after_attention, after_attention)) {
        return false;
    }

    const Tensor ffn_normalized = rms_norm(after_attention, weights.ffn_norm, config.rms_epsilon);
    const Tensor gate = linear(ffn_normalized, weights.gate);
    const Tensor up = linear(ffn_normalized, weights.up);
    std::vector<float> gated(gate.numel());
    for (std::size_t i = 0; i < gated.size(); ++i) {
        const float value = gate.data()[i];
        gated[i] = (value / (1.0f + std::exp(-value))) * up.data()[i];
    }
    const Tensor activation(gate.shape(), std::move(gated));
    const TransformerBlockOutput expected = transformer_block(input, positions, weights, config);
    return matches("block FFN RMSNorm", trace[5], ffn_normalized) &&
           matches("block SwiGLU", trace[6], activation) &&
           matches("block FFN residual", result.output, expected.output);
}

bool check_model(cublasHandle_t handle, const Fixture& fixture) {
    std::vector<Tensor> actual_layers;
    const Tensor actual = cuda_backend::model_logits_cuda(
        handle, fixture.token_ids, fixture.weights, fixture.config, &actual_layers);
    std::vector<Tensor> expected_layers;
    const Tensor expected = model_logits(fixture.token_ids, fixture.weights, fixture.config, &expected_layers);
    if (actual_layers.size() != expected_layers.size()) {
        std::cerr << "model layer output count mismatch\n";
        return false;
    }
    for (std::size_t i = 0; i < actual_layers.size(); ++i) {
        if (!matches("model layer " + std::to_string(i + 1), actual_layers[i], expected_layers[i])) {
            return false;
        }
    }
    if (!matches("model full logits", actual, expected)) {
        return false;
    }

    const std::vector<std::int32_t> prefix(fixture.token_ids.begin(), fixture.token_ids.begin() + 2);
    const Tensor prefix_logits = cuda_backend::model_logits_cuda(handle, prefix, fixture.weights, fixture.config);
    const std::size_t vocab = actual.shape()[1];
    const Tensor full_prefix({prefix.size(), vocab},
                             std::vector<float>(actual.data(), actual.data() + prefix.size() * vocab));
    return matches("model causal prefix logits", prefix_logits, full_prefix);
}

bool check_cached_model(cublasHandle_t handle, const Fixture& fixture) {
    constexpr std::size_t capacity = 5;
    cuda_backend::CachedModelCuda gpu(handle, fixture.weights, fixture.config, capacity);
    CachedModel cpu(fixture.weights, fixture.config, capacity);
    const auto& ids = fixture.token_ids;
    const auto check_lengths = [&](std::size_t expected) {
        if (gpu.size() != expected) {
            std::cerr << "GPU cache expected length " << expected << ", got " << gpu.size() << '\n';
            return false;
        }
        for (std::size_t layer = 0; layer < fixture.weights.layers.size(); ++layer) {
            const std::size_t actual = gpu.layer_cache_size(layer);
            if (actual != expected) {
                std::cerr << "GPU cache layer " << layer << " expected length " << expected
                          << ", got " << actual << '\n';
                return false;
            }
        }
        return true;
    };
    const auto compare_step = [&](std::string_view label, const std::vector<std::int32_t>& tokens,
                                  std::size_t expected_length) {
        const Tensor expected = cpu.forward(tokens);
        const Tensor actual = gpu.forward(tokens);
        return matches(label, actual, expected) && check_lengths(expected_length);
    };

    if (!check_lengths(0) || !compare_step("cached prefill", {ids[0], ids[1]}, 2)) {
        return false;
    }
    try {
        static_cast<void>(gpu.forward({ids[2], -1}));
        std::cerr << "GPU cache accepted an invalid token ID\n";
        return false;
    } catch (const std::out_of_range&) {
    }
    if (!check_lengths(2) || !compare_step("cached single-token retry", {ids[2]}, 3)) {
        return false;
    }
    try {
        static_cast<void>(gpu.forward({ids[3], ids[0], ids[1]}));
        std::cerr << "GPU cache accepted tokens beyond capacity\n";
        return false;
    } catch (const std::length_error&) {
    }
    if (!check_lengths(3) || !compare_step("cached multi-token retry", {ids[3], ids[0]}, capacity)) {
        return false;
    }
    std::cout << "GPU cache positions, rejection and retry PASS\n";
    return true;
}

bool check_gpu_generation_stops(cublasHandle_t handle, const Fixture& fixture) {
    const std::vector<std::int32_t> prompt(fixture.token_ids.begin(), fixture.token_ids.begin() + 2);
    const auto eos = greedy_next_token(model_logits(prompt, fixture.weights, fixture.config));
    const std::vector<std::int32_t> expected{eos};
    LoadedModel model{fixture.weights, fixture.config, prompt.size() + 3, eos};

    const auto eos_result = cuda_backend::generate_greedy_cuda(handle, model, prompt, 3);
    if (eos_result.token_ids != expected || eos_result.stop != GenerationStop::eos) {
        std::cerr << "GPU generation did not stop at the first sampled EOS\n";
        return false;
    }

    model.eos_token_id.reset();
    model.max_positions = prompt.size() + 1;
    const auto limited = cuda_backend::generate_greedy_cuda(handle, model, prompt, 3);
    if (limited.token_ids != expected || limited.stop != GenerationStop::context_limit) {
        std::cerr << "GPU generation did not stop at the context limit\n";
        return false;
    }
    std::cout << "GPU generation EOS and context limit PASS\n";
    return true;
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

void dump_fixture(cublasHandle_t handle, const Fixture& fixture) {
    std::vector<Tensor> layer_outputs;
    const Tensor logits = cuda_backend::model_logits_cuda(
        handle, fixture.token_ids, fixture.weights, fixture.config, &layer_outputs);
    const TransformerBlockConfig& config = fixture.config;
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    std::cout << "config " << config.query_heads << ' ' << config.kv_heads << ' ' << config.head_dim
              << ' ' << config.rms_epsilon << ' ' << config.rope_theta << '\n';
    std::cout << "tokens";
    for (const std::int32_t token_id : fixture.token_ids) {
        std::cout << ' ' << token_id;
    }
    std::cout << '\n';
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    print_tensor("embedding", fixture.weights.token_embedding);
    print_tensor("final_norm", fixture.weights.final_norm);
    for (std::size_t i = 0; i < fixture.weights.layers.size(); ++i) {
        const std::string prefix = "layer" + std::to_string(i) + ".";
        const TransformerBlockWeights& layer = fixture.weights.layers[i];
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

}  // namespace

int main(int argc, char** argv) {
    const bool should_dump = argc == 2 && std::string_view(argv[1]) == "--dump-fixture";
    if (argc != 1 && !should_dump) {
        std::cerr << "usage: model_cuda_test [--dump-fixture]\n";
        return EXIT_FAILURE;
    }
    cublasHandle_t handle = nullptr;
    if (!check_status(cublasCreate(&handle), "create cuBLAS handle")) {
        return EXIT_FAILURE;
    }

    bool passed = false;
    try {
        if (check_status(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH), "set FP32 math mode")) {
            const Fixture fixture = make_fixture();
            if (should_dump) {
                dump_fixture(handle, fixture);
                passed = true;
            } else {
                passed = check_hand_block(handle) && check_grouped_block(handle, fixture) &&
                         check_model(handle, fixture) && check_cached_model(handle, fixture) &&
                         check_gpu_generation_stops(handle, fixture);
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
    }
    const bool destroyed = check_status(cublasDestroy(handle), "destroy cuBLAS handle");
    return passed && destroyed ? EXIT_SUCCESS : EXIT_FAILURE;
}
