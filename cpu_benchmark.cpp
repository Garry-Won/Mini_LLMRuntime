#include "generation.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Clock = GenerationTiming::Clock;

double milliseconds(Clock::duration elapsed) {
    return std::chrono::duration<double, std::milli>(elapsed).count();
}

std::size_t read_count(std::string_view text, const char* name) {
    std::size_t value{};
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end) {
        throw std::invalid_argument(std::string("Invalid ") + name);
    }
    return value;
}

struct Sample {
    double prefill;
    double first;
    double decode;
    double generation;
};

double summarize(const char* label, const std::vector<Sample>& samples, double Sample::*field) {
    std::vector<double> values;
    values.reserve(samples.size());
    for (const auto& sample : samples) {
        values.push_back(sample.*field);
    }
    std::sort(values.begin(), values.end());
    const auto middle = values.size() / 2;
    const double median = (values[(values.size() - 1) / 2] + values[middle]) / 2.0;
    std::cout << label << " median=" << median << " min=" << values.front() << " max=" << values.back() << '\n';
    return median;
}

void print_ids(const char* label, const std::vector<std::int32_t>& ids) {
    std::cout << label;
    for (const auto id : ids) {
        std::cout << ' ' << id;
    }
    std::cout << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 8) {
            throw std::invalid_argument("Usage: cpu_benchmark <model_directory> <tokenizer.json> "
                                        "<cached|recompute> <max_new_tokens> <warmups> <repeats> <prompt>");
        }
        const std::string_view mode = argv[3];
        if (mode != "cached" && mode != "recompute") {
            throw std::invalid_argument("Expected cached or recompute mode");
        }
        const auto path = mode == "cached" ? GenerationMode::cached : GenerationMode::recompute;
        const auto max_new_tokens = read_count(argv[4], "max_new_tokens");
        const auto warmups = read_count(argv[5], "warmups");
        const auto repeats = read_count(argv[6], "repeats");
        if (max_new_tokens == 0 || repeats == 0) {
            throw std::invalid_argument("max_new_tokens and repeats must be positive");
        }

        const auto load_begin = Clock::now();
        const auto model = load_model(argv[1]);
        const auto model_load = Clock::now() - load_begin;
        const auto tokenizer_begin = Clock::now();
        const SmolTokenizer tokenizer(argv[2]);
        const auto tokenizer_load = Clock::now() - tokenizer_begin;
        if (tokenizer.vocab_size() != model.weights.token_embedding.shape()[0] ||
            model.eos_token_id != tokenizer.eos_token_id()) {
            throw std::invalid_argument("Tokenizer vocabulary size or EOS does not match the model");
        }
        const auto encode_begin = Clock::now();
        const auto prompt = tokenizer.encode(argv[7]);
        const auto encode = Clock::now() - encode_begin;

        for (std::size_t i = 0; i < warmups; ++i) {
            generate_greedy(model, prompt, max_new_tokens, path);
        }
        std::vector<Sample> samples;
        samples.reserve(repeats);
        GenerationResult expected{};
        for (std::size_t i = 0; i < repeats; ++i) {
            GenerationTiming timing;
            const auto begin = Clock::now();
            auto result = generate_greedy(model, prompt, max_new_tokens, path, nullptr, &timing);
            const auto generation = Clock::now() - begin;
            if (i == 0) {
                expected = std::move(result);
            } else if (result.token_ids != expected.token_ids || result.stop != expected.stop) {
                throw std::runtime_error("Generation changed between benchmark repeats");
            }
            samples.push_back({milliseconds(timing.prefill), milliseconds(timing.first_token),
                               milliseconds(timing.decode), milliseconds(generation)});
        }

        const auto generated = expected.token_ids.size();
        const auto continuation_begin = Clock::now();
        const auto continuation = tokenizer.decode(expected.token_ids, true);
        const auto text_decode = Clock::now() - continuation_begin;
        std::cout << std::fixed << std::setprecision(3)
                  << "mode=" << mode << " prompt_tokens=" << prompt.size() << " new_tokens=" << generated
                  << " max_new_tokens=" << max_new_tokens << " warmups=" << warmups << " repeats=" << repeats << '\n'
                  << "model_load_ms=" << milliseconds(model_load) << " tokenizer_load_ms=" << milliseconds(tokenizer_load)
                  << " tokenize_ms=" << milliseconds(encode) << " text_decode_ms=" << milliseconds(text_decode) << '\n';
        print_ids("prompt_ids", prompt);
        print_ids("new_ids", expected.token_ids);
        const char* stop = expected.stop == GenerationStop::eos ? "eos" :
                           expected.stop == GenerationStop::context_limit ? "context_limit" : "max_new_tokens";
        std::cout << "stop=" << stop << '\n';
        for (std::size_t i = 0; i < samples.size(); ++i) {
            const auto& [prefill, first, decode, generation] = samples[i];
            std::cout << "trial=" << i + 1 << " prefill_ms=" << prefill << " ttft_ms=" << first
                      << " decode_ms=" << decode << " generation_ms=" << generation << '\n';
        }
        const double prefill = summarize("prefill_ms", samples, &Sample::prefill);
        summarize("model_ttft_ms", samples, &Sample::first);
        const double generation = summarize("generation_ms", samples, &Sample::generation);
        std::cout << "prefill_tokens_per_second=" << 1000.0 * prompt.size() / prefill
                  << " generation_tokens_per_second=" << 1000.0 * generated / generation << '\n';
        if (generated > 1) {
            const double decode = summarize("decode_ms", samples, &Sample::decode);
            std::cout << "decode_ms_per_token=" << decode / (generated - 1)
                      << " decode_tokens_per_second=" << 1000.0 * (generated - 1) / decode << '\n';
        } else {
            std::cout << "decode_ms_per_token=N/A decode_tokens_per_second=N/A\n";
        }
        std::cout << "Continuation:\n" << continuation << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
