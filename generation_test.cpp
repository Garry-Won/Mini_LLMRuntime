#include "generation.hpp"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {

bool matches(const char* label, const GenerationResult& result,
             const std::vector<std::int32_t>& expected, GenerationStop stop) {
    if (result.token_ids != expected || result.stop != stop) {
        std::cerr << label << ": unexpected sequence or stop reason\n";
        return false;
    }
    return true;
}

bool rejects_prompt(const LoadedModel& model, const std::vector<std::int32_t>& prompt) {
    try {
        static_cast<void>(generate_greedy(model, prompt, 0));
    } catch (const std::logic_error&) {
        return true;
    }
    return false;
}

} // namespace

int main() {
    const Tensor norm({2}, {1, 1});
    const Tensor zero_projection({2, 2}, {0, 0, 0, 0});
    const TransformerBlockWeights zero_block{
        norm, zero_projection, zero_projection, zero_projection, zero_projection, norm,
        Tensor({1, 2}, {0, 0}), Tensor({1, 2}, {0, 0}), Tensor({2, 1}, {0, 0})
    };
    LoadedModel model{
        {Tensor({3, 2}, {4, 1, 1, 2, 0, 1}), {zero_block}, norm},
        {1, 1, 2, 1e-5f, 10000.0}, 4, 0
    };

    if (!matches("append before selecting the next token", generate_greedy(model, {2}, 4),
                 {1, 0}, GenerationStop::eos) ||
        !matches("EOS in prompt", generate_greedy(model, {0, 2}, 2),
                 {1, 0}, GenerationStop::eos) ||
        !matches("generation limit", generate_greedy(model, {2}, 1),
                 {1}, GenerationStop::max_new_tokens) ||
        !matches("zero generation budget", generate_greedy(model, {2}, 0),
                 {}, GenerationStop::max_new_tokens) ||
        !matches("remaining context budget", generate_greedy(model, {2, 2, 2}, 3),
                 {1}, GenerationStop::context_limit) ||
        !matches("full context", generate_greedy(model, {2, 2, 2, 2}, 1),
                 {}, GenerationStop::context_limit) ||
        !matches("both limits reached", generate_greedy(model, {2, 2, 2}, 1),
                 {1}, GenerationStop::max_new_tokens)) {
        return 1;
    }
    model.eos_token_id = std::nullopt;
    if (!matches("EOS absent", generate_greedy(model, {2}, 3),
                 {1, 0, 0}, GenerationStop::max_new_tokens)) {
        return 1;
    }
    if (!rejects_prompt(model, {}) || !rejects_prompt(model, {2, 2, 2, 2, 2}) ||
        !rejects_prompt(model, {-1}) || !rejects_prompt(model, {3})) {
        std::cerr << "accepted an invalid prompt\n";
        return 1;
    }
    const Tensor tied_logits({2, 3}, {9, 0, 0, 1, 2, 2});
    if (greedy_next_token(tied_logits) != 1) {
        std::cerr << "greedy selection did not pick the first maximum in the last row\n";
        return 1;
    }
    std::cout << "greedy generation ok\n";
    return 0;
}
