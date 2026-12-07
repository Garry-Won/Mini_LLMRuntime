#pragma once

#include "model.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>

struct LoadedModel {
    ModelWeights weights;
    TransformerBlockConfig config;
    std::size_t max_positions;
    std::optional<std::int32_t> eos_token_id;
};

LoadedModel load_model(const std::filesystem::path& directory);
