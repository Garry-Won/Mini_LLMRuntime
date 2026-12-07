#pragma once

#include "model_loader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

enum class GenerationStop {
    eos,
    max_new_tokens,
    context_limit
};

struct GenerationResult {
    std::vector<std::int32_t> token_ids;
    GenerationStop stop;
};

enum class GenerationMode {
    recompute,
    cached
};

struct GenerationStep {
    std::size_t start_position;
    std::size_t input_count;
    std::size_t cache_length;
    std::vector<float> last_logits;
};

struct GenerationTiming {
    using Clock = std::chrono::steady_clock;

    Clock::duration prefill{};
    Clock::duration first_token{};
    Clock::duration decode{};
    Clock::duration setup{};
};

inline std::int32_t greedy_next_token(const Tensor& logits) {
    const auto& shape = logits.shape();
    if (shape.size() != 2 || shape[1] - 1 > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Greedy selection requires [positions, vocabulary] logits with int32 token IDs");
    }
    const auto vocab = shape[1];
    const float* last = logits.data() + (shape[0] - 1) * vocab;
    if (!std::all_of(last, last + vocab, [](float score) { return std::isfinite(score); })) {
        throw std::runtime_error("Non-finite logits at the last position");
    }
    return static_cast<std::int32_t>(std::max_element(last, last + vocab) - last);
}

namespace generation_detail {

template <class Cache, class MakeCache>
GenerationResult generate_greedy_impl(const LoadedModel& model,
                                      const std::vector<std::int32_t>& prompt,
                                      std::size_t max_new_tokens, GenerationMode mode,
                                      MakeCache make_cache, std::vector<GenerationStep>* trace,
                                      GenerationTiming* timing) {
    using Clock = GenerationTiming::Clock;
    const auto request_begin = timing ? Clock::now() : Clock::time_point{};
    if (prompt.empty()) {
        throw std::invalid_argument("Generation requires at least one prompt token");
    }
    if (prompt.size() > model.max_positions) {
        throw std::invalid_argument("Prompt exceeds max_position_embeddings");
    }
    const auto vocab = model.weights.token_embedding.shape()[0];
    for (const auto id : prompt) {
        if (id < 0 || static_cast<std::size_t>(id) >= vocab) {
            throw std::out_of_range("Prompt token ID is out of bounds");
        }
    }

    const auto remaining_positions = model.max_positions - prompt.size();
    const auto steps = std::min(max_new_tokens, remaining_positions);
    auto stop = max_new_tokens <= remaining_positions ? GenerationStop::max_new_tokens
                                                      : GenerationStop::context_limit;
    std::optional<Cache> cache;
    std::vector<std::int32_t> context;
    if (mode == GenerationMode::cached) {
        if (steps != 0) {
            // The final sampled ID has no subsequent forward.
            make_cache(cache, prompt.size() + steps - 1);
        }
    } else {
        context = prompt;
        context.reserve(prompt.size() + steps);
    }
    std::vector<std::int32_t> generated;
    generated.reserve(steps);
    std::vector<GenerationStep> recorded;
    if (trace != nullptr) {
        recorded.reserve(steps);
    }
    GenerationTiming measured;
    Clock::time_point first_token_ready;
    Clock::time_point last_token_ready;
    for (std::size_t i = 0; i < steps; ++i) {
        const auto start = cache ? cache->size() : 0;
        const auto prefill_begin = timing && i == 0 ? Clock::now() : Clock::time_point{};
        const Tensor logits = cache
            ? (i == 0 ? cache->forward(prompt) : cache->forward({generated.back()}))
            : model_logits(context, model.weights, model.config);
        if (timing && i == 0) {
            measured.setup = prefill_begin - request_begin;
            measured.prefill = Clock::now() - prefill_begin;
        }
        const auto next = greedy_next_token(logits);
        if (trace != nullptr) {
            const float* end = logits.data() + logits.numel();
            recorded.push_back({start, logits.shape()[0], cache ? cache->size() : 0,
                                std::vector<float>(end - vocab, end)});
        }
        generated.push_back(next);
        if (timing) {
            last_token_ready = Clock::now();
            if (i == 0) {
                first_token_ready = last_token_ready;
            }
        }
        if (model.eos_token_id && next == *model.eos_token_id) {
            stop = GenerationStop::eos;
            break;
        }
        if (!cache) {
            context.push_back(next);
        }
    }
    if (trace != nullptr) {
        *trace = std::move(recorded);
    }
    if (timing) {
        if (!generated.empty()) {
            measured.first_token = first_token_ready - request_begin;
            measured.decode = last_token_ready - first_token_ready;
        }
        *timing = measured;
    }
    return {std::move(generated), stop};
}

}  // namespace generation_detail

inline GenerationResult generate_greedy(const LoadedModel& model,
                                        const std::vector<std::int32_t>& prompt,
                                        std::size_t max_new_tokens,
                                        GenerationMode mode = GenerationMode::recompute,
                                        std::vector<GenerationStep>* trace = nullptr,
                                        GenerationTiming* timing = nullptr) {
    return generation_detail::generate_greedy_impl<CachedModel>(
        model, prompt, max_new_tokens, mode,
        [&model](std::optional<CachedModel>& cache, std::size_t capacity) {
            cache.emplace(model.weights, model.config, capacity);
        },
        trace, timing);
}
