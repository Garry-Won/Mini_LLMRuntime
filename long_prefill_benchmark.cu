#include "generation_cuda.cuh"
#include "tokenizer.hpp"

#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

using Clock = GenerationTiming::Clock;

double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

std::size_t read_count(std::string_view text, const char* name) {
    std::size_t value{};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
        throw std::invalid_argument(std::string("Invalid ") + name);
    }
    return value;
}

const char* stop_name(GenerationStop stop) {
    switch (stop) {
    case GenerationStop::eos: return "eos";
    case GenerationStop::max_new_tokens: return "max_new_tokens";
    case GenerationStop::context_limit: return "context_limit";
    }
    throw std::logic_error("Unknown generation stop reason");
}

void print_ids(const std::vector<std::int32_t>& ids) {
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i != 0) {
            std::cout << ',';
        }
        std::cout << ids[i];
    }
}

void check_cublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusName(status));
    }
}

void verify_repeat(std::optional<GenerationResult>& expected, const GenerationResult& result) {
    if (!expected) {
        expected = result;
        return;
    }
    if (result.token_ids != expected->token_ids || result.stop != expected->stop) {
        throw std::runtime_error("Generation changed between runs on the same backend");
    }
}

}  // namespace

int main(int argc, char** argv) {
    cublasHandle_t handle = nullptr;
    try {
        if (argc != 9) {
            throw std::invalid_argument(
                "Usage: long_prefill_benchmark <cpu|gpu> <model_directory> <tokenizer.json> "
                "<prompt_file> <prompt_tokens> <max_new_tokens> <warmups> <repeats>");
        }
        const std::string_view backend = argv[1];
        if (backend != "cpu" && backend != "gpu") {
            throw std::invalid_argument("Expected cpu or gpu backend");
        }
        const auto prompt_tokens = read_count(argv[5], "prompt_tokens");
        const auto max_new = read_count(argv[6], "max_new_tokens");
        const auto warmups = read_count(argv[7], "warmups");
        const auto repeats = read_count(argv[8], "repeats");
        if (prompt_tokens == 0 || max_new == 0 || repeats == 0) {
            throw std::invalid_argument("prompt_tokens, max_new_tokens and repeats must be positive");
        }

        const auto model = load_model(argv[2]);
        const SmolTokenizer tokenizer(argv[3]);
        if (tokenizer.vocab_size() != model.weights.token_embedding.shape()[0] ||
            model.eos_token_id != tokenizer.eos_token_id()) {
            throw std::invalid_argument("Tokenizer vocabulary size or EOS does not match the model");
        }
        if (prompt_tokens >= model.max_positions) {
            throw std::invalid_argument("Prompt must leave at least one position available for generation");
        }

        std::ifstream input(argv[4], std::ios::binary);
        if (!input) {
            throw std::runtime_error(std::string("Cannot open prompt file: ") + argv[4]);
        }
        const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        auto prompt = tokenizer.encode(text);
        if (prompt.size() < prompt_tokens) {
            throw std::invalid_argument("Prompt file provides only " + std::to_string(prompt.size()) +
                                        " tokens");
        }
        prompt.resize(prompt_tokens);

        if (backend == "gpu") {
            check_cublas(cublasCreate(&handle), "create cuBLAS handle");
            check_cublas(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH), "set cuBLAS FP32 math mode");
        }
        const auto generate = [&](GenerationTiming* timing) {
            if (backend == "gpu") {
                return cuda_backend::generate_greedy_cuda(handle, model, prompt, max_new, nullptr, timing);
            }
            return generate_greedy(model, prompt, max_new, GenerationMode::cached, nullptr, timing);
        };

        std::cout << "PROMPT\t";
        print_ids(prompt);
        std::cout << '\n' << std::flush;
        std::optional<GenerationResult> expected;
        for (std::size_t i = 0; i < warmups; ++i) {
            std::cerr << backend << " prompt_tokens=" << prompt_tokens << " warmup " << i + 1
                      << '/' << warmups << '\n';
            verify_repeat(expected, generate(nullptr));
        }

        std::cout << std::fixed << std::setprecision(6);
        for (std::size_t i = 0; i < repeats; ++i) {
            std::cerr << backend << " prompt_tokens=" << prompt_tokens << " trial " << i + 1
                      << '/' << repeats << '\n';
            GenerationTiming timing;
            const auto begin = Clock::now();
            const auto result = generate(&timing);
            const auto elapsed = Clock::now() - begin;
            verify_repeat(expected, result);

            std::cout << "TIMING\t" << backend << '\t' << prompt_tokens << '\t' << i + 1 << '\t'
                      << result.token_ids.size() << '\t' << milliseconds(timing.setup) << '\t'
                      << milliseconds(timing.prefill) << '\t' << milliseconds(timing.first_token) << '\t'
                      << milliseconds(timing.decode) << '\t' << milliseconds(elapsed) << '\t'
                      << stop_name(result.stop) << '\t';
            print_ids(result.token_ids);
            std::cout << '\n' << std::flush;
        }
        if (handle != nullptr) {
            const auto cleanup = cublasDestroy(handle);
            handle = nullptr;
            check_cublas(cleanup, "destroy cuBLAS handle");
        }
        return 0;
    } catch (const std::exception& error) {
        if (handle != nullptr) {
            cublasDestroy(handle);
        }
        std::cerr << "Long Prefill benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
