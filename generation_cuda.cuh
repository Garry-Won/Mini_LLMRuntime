#pragma once

#include "cached_model_cuda.cuh"
#include "generation.hpp"

namespace cuda_backend {

inline GenerationResult generate_greedy_cuda(cublasHandle_t handle, const LoadedModel& model,
                                             const std::vector<std::int32_t>& prompt,
                                             std::size_t max_new_tokens,
                                             std::vector<GenerationStep>* trace = nullptr,
                                             GenerationTiming* timing = nullptr) {
    return generation_detail::generate_greedy_impl<CachedModelCuda>(
        model, prompt, max_new_tokens, GenerationMode::cached,
        [handle, &model](std::optional<CachedModelCuda>& cache, std::size_t capacity) {
            cache.emplace(handle, model.weights, model.config, capacity);
        },
        trace, timing);
}

}  // namespace cuda_backend
