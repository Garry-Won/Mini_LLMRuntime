#include "generation_cuda.cuh"
#include "tokenizer.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::size_t parse_limit(std::string_view text) {
    std::size_t limit{};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), limit);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
        throw std::invalid_argument("Invalid max_new_tokens: " + std::string(text));
    }
    return limit;
}

const char* stop_name(GenerationStop stop) {
    switch (stop) {
    case GenerationStop::eos: return "eos";
    case GenerationStop::max_new_tokens: return "max_new_tokens";
    case GenerationStop::context_limit: return "context_limit";
    }
    throw std::logic_error("Unknown generation stop reason");
}

void print_ids(const char* label, const std::vector<std::int32_t>& ids) {
    std::cout << label;
    for (const auto id : ids) {
        std::cout << ' ' << id;
    }
    std::cout << '\n';
}

void check_cublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusName(status));
    }
}

void verify_step(const GenerationStep& cpu, const GenerationStep& gpu, std::size_t start,
                 std::size_t input_count, std::size_t vocab) {
    const auto end = start + input_count;
    if (cpu.start_position != start || gpu.start_position != start ||
        cpu.input_count != input_count || gpu.input_count != input_count ||
        cpu.cache_length != end || gpu.cache_length != end ||
        cpu.last_logits.size() != vocab || gpu.last_logits.size() != vocab) {
        throw std::runtime_error("Unexpected forward positions or logits shape");
    }
    constexpr float atol = 1e-4f;
    constexpr float rtol = 1e-5f;
    float max_error = 0.0f;
    for (std::size_t id = 0; id < vocab; ++id) {
        const float expected = cpu.last_logits[id];
        const float actual = gpu.last_logits[id];
        const float error = std::abs(actual - expected);
        if (!std::isfinite(actual) || !std::isfinite(expected) ||
            error > atol + rtol * std::abs(expected)) {
            throw std::runtime_error("Logits differ at position " + std::to_string(end - 1) +
                                     ", token ID " + std::to_string(id) +
                                     ": CPU=" + std::to_string(expected) +
                                     ", GPU=" + std::to_string(actual));
        }
        max_error = std::max(max_error, error);
    }
    std::cout << (start == 0 ? "Prefill" : "Decode") << " start=" << start
              << " input=" << input_count << " cache_length=" << end
              << " max_abs_logits_error=" << max_error << '\n';
}

void verify_layer_lengths(cublasHandle_t handle, const LoadedModel& model,
                          const std::vector<std::int32_t>& prompt,
                          const std::vector<std::int32_t>& generated) {
    if (generated.empty()) {
        return;
    }
    cuda_backend::CachedModelCuda cache(handle, model.weights, model.config,
                                        prompt.size() + generated.size() - 1);
    for (std::size_t step = 0; step < generated.size(); ++step) {
        const Tensor logits = step == 0 ? cache.forward(prompt) : cache.forward({generated[step - 1]});
        const auto expected = prompt.size() + step;
        if (cache.size() != expected || greedy_next_token(logits) != generated[step]) {
            throw std::runtime_error("GPU cache replay disagrees with generation");
        }
        for (std::size_t layer = 0; layer < model.weights.layers.size(); ++layer) {
            if (cache.layer_cache_size(layer) != expected) {
                throw std::runtime_error("Failed to advance cache for layer " + std::to_string(layer));
            }
        }
    }
    std::cout << "Validated all " << model.weights.layers.size()
              << " layer cache lengths in every forward\n";
}

GenerationResult verify_generation(cublasHandle_t handle, const LoadedModel& model,
                                   const std::vector<std::int32_t>& prompt, std::size_t steps) {
    std::vector<GenerationStep> cpu_trace;
    std::vector<GenerationStep> gpu_trace;
    const auto cpu = generate_greedy(model, prompt, steps, GenerationMode::cached, &cpu_trace);
    const auto gpu = cuda_backend::generate_greedy_cuda(handle, model, prompt, steps, &gpu_trace);
    if (cpu.token_ids != gpu.token_ids || cpu.stop != gpu.stop ||
        cpu_trace.size() != gpu.token_ids.size() || gpu_trace.size() != gpu.token_ids.size()) {
        throw std::runtime_error("GPU and CPU generated different token IDs or stop reasons");
    }

    const auto vocab = model.weights.token_embedding.shape()[0];
    for (std::size_t step = 0; step < gpu_trace.size(); ++step) {
        const auto start = step == 0 ? 0 : prompt.size() + step - 1;
        verify_step(cpu_trace[step], gpu_trace[step], start, step == 0 ? prompt.size() : 1, vocab);
    }
    verify_layer_lengths(handle, model, prompt, gpu.token_ids);
    std::cout << "CPU/GPU generation verified (atol=1e-4, rtol=1e-5)\n";
    return gpu;
}

}  // namespace

int main(int argc, char** argv) {
    cublasHandle_t handle = nullptr;
    try {
        const std::string_view mode = argc > 2 ? argv[2] : "";
        if (argc != 6 || (mode != "--generate-text" && mode != "--verify-text")) {
            throw std::invalid_argument("Usage: mini_llm_runtime_cuda <model_directory> "
                                        "{--generate-text|--verify-text} <tokenizer.json> "
                                        "<max_new_tokens> <prompt>");
        }
        const auto steps = parse_limit(argv[4]);
        const SmolTokenizer tokenizer(argv[3]);
        const auto prompt = tokenizer.encode(argv[5]);
        if (prompt.empty()) {
            throw std::invalid_argument("Generation requires at least one prompt token");
        }
        const auto model = load_model(argv[1]);
        if (tokenizer.vocab_size() != model.weights.token_embedding.shape()[0] ||
            model.eos_token_id != tokenizer.eos_token_id()) {
            throw std::invalid_argument("Tokenizer vocabulary size or EOS does not match the model");
        }

        check_cublas(cublasCreate(&handle), "create cuBLAS handle");
        check_cublas(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH), "set cuBLAS FP32 math mode");
        const auto result = mode == "--verify-text"
            ? verify_generation(handle, model, prompt, steps)
            : cuda_backend::generate_greedy_cuda(handle, model, prompt, steps);
        const auto cleanup = cublasDestroy(handle);
        handle = nullptr;
        check_cublas(cleanup, "destroy cuBLAS handle");

        print_ids("Prompt token IDs:", prompt);
        print_ids("Generated token IDs:", result.token_ids);
        std::cout << "Stop reason: " << stop_name(result.stop)
                  << "\nContinuation:\n" << tokenizer.decode(result.token_ids, true);
    } catch (const std::exception& error) {
        if (handle != nullptr) {
            cublasDestroy(handle);
        }
        std::cerr << "CUDA runtime failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
