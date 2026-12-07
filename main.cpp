#include "generation.hpp"
#include "model_loader.hpp"
#include "tokenizer.hpp"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::int32_t parse_token(std::string_view text) {
    std::int32_t id{};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), id);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || id < 0) {
        throw std::invalid_argument("Invalid token ID: " + std::string(text));
    }
    return id;
}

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
    case GenerationStop::eos:
        return "eos";
    case GenerationStop::max_new_tokens:
        return "max_new_tokens";
    case GenerationStop::context_limit:
        return "context_limit";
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

void print_tensor(const std::string& name, const Tensor& tensor) {
    std::cout << name << ' ' << tensor.shape()[0] << ' ' << tensor.shape()[1];
    for (std::size_t i = 0; i < tensor.numel(); ++i) {
        std::cout << ' ' << tensor.data()[i];
    }
    std::cout << '\n';
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        std::cout << "Mini_LLMRuntime ready\n";
        return 0;
    }
    try {
        const std::string_view mode = argc > 2 ? argv[2] : "";
        if (mode == "--generate-text") {
            if (argc != 6) {
                throw std::invalid_argument("Usage: mini_llm_runtime <model_directory> "
                                            "--generate-text <tokenizer.json> <max_new_tokens> <prompt>");
            }
            const auto max_new_tokens = parse_limit(argv[4]);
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
            const auto result = generate_greedy(model, prompt, max_new_tokens, GenerationMode::cached);
            print_ids("Prompt token IDs:", prompt);
            print_ids("Generated token IDs:", result.token_ids);
            std::cout << "Stop reason: " << stop_name(result.stop)
                      << "\nContinuation:\n" << tokenizer.decode(result.token_ids, true);
            return 0;
        }
        const bool trace = mode == "--trace";
        const bool cached = mode == "--generate-cached";
        const bool generate = mode == "--generate" || cached;
        if (generate && argc < 5) {
            throw std::invalid_argument("Usage: mini_llm_runtime <model_directory> "
                                        "{--generate|--generate-cached} <max_new_tokens> <token_id>...");
        }
        const auto max_new_tokens = generate ? parse_limit(argv[3]) : 0;
        const int first_token = generate ? 4 : (trace ? 3 : 2);
        std::vector<std::int32_t> token_ids;
        for (int i = first_token; i < argc; ++i) {
            token_ids.push_back(parse_token(argv[i]));
        }
        if (trace && token_ids.empty()) {
            throw std::invalid_argument("--trace requires at least one token ID");
        }

        const auto model = load_model(argv[1]);
        if (generate) {
            const auto result = generate_greedy(
                model, token_ids, max_new_tokens, cached ? GenerationMode::cached : GenerationMode::recompute);
            print_ids("Generated token IDs:", result.token_ids);
            std::cout << "Stop reason: " << stop_name(result.stop) << '\n';
            return 0;
        }
        if (token_ids.empty()) {
            std::cout << "Loaded " << model.weights.layers.size() << " layers"
                      << ", vocab=" << model.weights.token_embedding.shape()[0]
                      << ", hidden=" << model.weights.token_embedding.shape()[1]
                      << ", max_positions=" << model.max_positions << '\n';
            return 0;
        }
        if (token_ids.size() > model.max_positions) {
            throw std::invalid_argument("Token count exceeds max_position_embeddings");
        }

        std::vector<Tensor> layers;
        const Tensor logits = model_logits(token_ids, model.weights, model.config, trace ? &layers : nullptr);
        const auto vocab = logits.shape()[1];
        const auto next_token = greedy_next_token(logits);
        if (trace) {
            std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
            for (std::size_t i = 0; i < layers.size(); ++i) {
                print_tensor("layer." + std::to_string(i), layers[i]);
            }
            print_tensor("logits", logits);
            std::cout << "argmax " << next_token << '\n';
        } else {
            std::cout << "Logits [" << logits.shape()[0] << ',' << vocab << "]"
                      << ", last-position argmax=" << next_token << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << "Runtime failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
