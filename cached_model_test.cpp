#include "generation.hpp"
#include "model_loader.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Error, typename Operation>
void expect_error(Operation operation, const char* message) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

void require_length(const CachedModel& cache, std::size_t layers, std::size_t length) {
    require(cache.size() == length, "model cache length mismatch");
    for (std::size_t layer = 0; layer < layers; ++layer) {
        require(cache.layer_cache(layer).size() == length, "layer cache length mismatch");
    }
}

LoadedModel toy_model() {
    const Tensor norm({2}, {1, 1});
    const Tensor identity({2, 2}, {1, 0, 0, 1});
    const Tensor zero({2, 2}, {0, 0, 0, 0});
    const TransformerBlockWeights block{
        norm, identity, identity, identity, zero, norm,
        Tensor({1, 2}, {1, 0}), Tensor({1, 2}, {1, 0}), Tensor({2, 1}, {0, 0})
    };
    return {{Tensor({3, 2}, {4, 1, 1, 2, 0, 1}), {block, block}, norm},
            {1, 1, 2, 1e-5f, 10000.0}, 4, 0};
}

void test_state() {
    auto model = toy_model();
    auto& weights = model.weights;
    CachedModel cache(weights, model.config, 3);
    require_length(cache, 2, 0);

    const auto prefill = cache.forward({2, 1});
    const auto full_prefill = model_logits({2, 1}, weights, model.config);
    require(prefill.shape() == full_prefill.shape() &&
                std::equal(prefill.data(), prefill.data() + prefill.numel(), full_prefill.data()),
            "cached prefill logits differ from full prefill");
    require_length(cache, 2, 2);

    const Tensor down = weights.layers[1].down;
    weights.layers[1].down = Tensor({1, 1}, {1});
    expect_error<std::invalid_argument>([&] { static_cast<void>(cache.forward({0})); },
                                        "invalid later layer was accepted");
    require_length(cache, 2, 2);
    weights.layers[1].down = down;

    const Tensor norm = weights.final_norm;
    weights.final_norm = Tensor({1}, {1});
    expect_error<std::invalid_argument>([&] { static_cast<void>(cache.forward({0})); },
                                        "invalid output norm was accepted");
    require_length(cache, 2, 2);
    weights.final_norm = norm;

    const auto retried = cache.forward({0});
    const auto full = model_logits({2, 1, 0}, weights, model.config);
    require(retried.shape() == std::vector<std::size_t>({1, 3}) &&
                std::equal(retried.data(), retried.data() + retried.numel(), full.data() + 6),
            "retry produced the wrong decode logits");
    require_length(cache, 2, 3);
    expect_error<std::length_error>([&] { static_cast<void>(cache.forward({0})); },
                                    "accepted a position beyond model cache capacity");
    require_length(cache, 2, 3);
}

GenerationResult compare_generation(const LoadedModel& model,
                                    const std::vector<std::int32_t>& prompt, std::size_t steps,
                                    bool print_steps = false) {
    std::vector<GenerationStep> full_trace;
    std::vector<GenerationStep> cached_trace;
    const auto full = generate_greedy(model, prompt, steps, GenerationMode::recompute, &full_trace);
    auto cached = generate_greedy(model, prompt, steps, GenerationMode::cached, &cached_trace);
    require(cached.token_ids == full.token_ids && cached.stop == full.stop,
            "cached generation changed an ID or the stop reason");
    require(full_trace.size() == cached_trace.size() && cached_trace.size() == cached.token_ids.size(),
            "generation trace did not record one forward per predicted token");

    for (std::size_t i = 0; i < cached_trace.size(); ++i) {
        const auto& a = cached_trace[i];
        const auto& b = full_trace[i];
        const auto context_length = prompt.size() + i;
        require(a.start_position == (i == 0 ? 0 : context_length - 1) &&
                    a.input_count == (i == 0 ? prompt.size() : 1) && a.cache_length == context_length,
                "cached generation used the wrong positions");
        require(b.start_position == 0 && b.input_count == context_length && b.cache_length == 0,
                "full recomputation used the wrong positions");
        if (a.last_logits != b.last_logits) {
            throw std::runtime_error("Last-position logits differ at generation step " + std::to_string(i + 1));
        }
        if (print_steps) {
            std::cout << "step " << i + 1 << ": cached positions [" << a.start_position
                      << ',' << a.start_position + a.input_count << "), cache_length=" << a.cache_length
                      << ", full_input=" << b.input_count << ", token=" << cached.token_ids[i]
                      << ", " << a.last_logits.size() << " logits equal\n";
        }
    }
    return cached;
}

void test_boundaries() {
    const auto model = toy_model();
    const auto eos = compare_generation(model, {2}, 4);
    require(eos.token_ids == std::vector<std::int32_t>({1, 0}) && eos.stop == GenerationStop::eos,
            "cached path did not stop at a newly predicted EOS");
    const auto context = compare_generation(model, {0, 2, 2}, 4);
    require(context.token_ids == std::vector<std::int32_t>({1}) && context.stop == GenerationStop::context_limit,
            "cached path exceeded the remaining context");
    const auto full_context = compare_generation(model, {2, 2, 2, 2}, 4);
    require(full_context.token_ids.empty() && full_context.stop == GenerationStop::context_limit,
            "cached path ran with a full context");
    const auto zero = compare_generation(model, {2}, 0);
    require(zero.token_ids.empty() && zero.stop == GenerationStop::max_new_tokens,
            "zero budget should return without a forward");
}

void test_real_model(const std::filesystem::path& directory) {
    const auto model = load_model(directory);
    require(model.weights.layers.size() == 30, "expected the 30-layer SmolLM2 model");
    std::cout << "prompt: 42\n" << std::flush;
    const auto single = compare_generation(model, {42}, 4, true);
    require(single.stop == GenerationStop::max_new_tokens && single.token_ids.size() == 4,
            "expected four generated IDs for the single-token prompt");
    std::cout << "prompt: 42 314 1592 2718 0\n" << std::flush;
    const auto multi = compare_generation(model, {42, 314, 1592, 2718, 0}, 3, true);
    require(multi.stop == GenerationStop::max_new_tokens && multi.token_ids.size() == 3,
            "expected three generated IDs for the five-token prompt");
    std::cout << "Real 30-layer cached generation matches full recomputation\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--real-model") {
            test_real_model(argv[2]);
        } else if (argc == 1) {
            test_state();
            test_boundaries();
            std::cout << "cached model generation ok\n";
        } else {
            throw std::runtime_error("Usage: cached_model_test [--real-model model_directory]");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
