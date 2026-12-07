#include "model_loader.hpp"
#include "picojson.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

struct ModelShape {
    std::size_t vocab;
    std::size_t hidden;
    std::size_t ffn;
    std::size_t layers;
    std::size_t max_positions;
    TransformerBlockConfig block;
    std::optional<std::int32_t> eos_token_id;
};

const picojson::value& field(const picojson::object& config, const std::string& name) {
    const auto entry = config.find(name);
    if (entry == config.end()) {
        throw std::runtime_error("Missing config field: " + name);
    }
    return entry->second;
}

double number(const picojson::object& config, const std::string& name) {
    const auto& value = field(config, name);
    if (!value.is<double>() || !std::isfinite(value.get<double>())) {
        throw std::runtime_error("Expected a finite number for config field: " + name);
    }
    return value.get<double>();
}

std::size_t dimension(const picojson::object& config, const std::string& name) {
    const double value = number(config, name);
    if (value < 1 || value > std::numeric_limits<std::uint32_t>::max() || std::floor(value) != value) {
        throw std::runtime_error("Expected a positive integer dimension: " + name);
    }
    return static_cast<std::size_t>(value);
}

ModelShape read_config(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open config.json");
    }
    const std::string text{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    picojson::value root;
    std::string error;
    const auto end = picojson::parse(root, text.begin(), text.end(), &error);
    if (!error.empty() || !root.is<picojson::object>() ||
        std::any_of(end, text.end(), [](char c) { return c != ' ' && c != '\t' && c != '\r' && c != '\n'; })) {
        throw std::runtime_error("Invalid config.json" + (error.empty() ? "" : ": " + error));
    }

    const auto& config = root.get<picojson::object>();
    const auto& type = field(config, "model_type");
    const auto& activation = field(config, "hidden_act");
    const auto& tied = field(config, "tie_word_embeddings");
    if (!type.is<std::string>() || type.get<std::string>() != "llama" ||
        !activation.is<std::string>() || activation.get<std::string>() != "silu" ||
        !tied.is<bool>() || !tied.get<bool>()) {
        throw std::runtime_error("Expected a Llama SiLU model with tied embeddings");
    }
    for (const char* name : {"attention_bias", "mlp_bias", "rope_interleaved"}) {
        const auto entry = config.find(name);
        if (entry != config.end() && (!entry->second.is<bool>() || entry->second.get<bool>())) {
            throw std::runtime_error(std::string("Unsupported config field: ") + name);
        }
    }
    const auto scaling = config.find("rope_scaling");
    if (scaling != config.end() && !scaling->second.is<picojson::null>()) {
        throw std::runtime_error("Unsupported config field: rope_scaling");
    }

    const std::size_t hidden = dimension(config, "hidden_size");
    const std::size_t query_heads = dimension(config, "num_attention_heads");
    const std::size_t kv_heads = dimension(config, "num_key_value_heads");
    const std::size_t head_dim = hidden / query_heads;
    const auto head_field = config.find("head_dim");
    if (hidden % query_heads != 0 || query_heads % kv_heads != 0 || head_dim % 2 != 0 ||
        (head_field != config.end() && dimension(config, "head_dim") != head_dim)) {
        throw std::runtime_error("Incompatible hidden size or attention head dimensions");
    }
    const double epsilon = number(config, "rms_norm_eps");
    const double theta = number(config, "rope_theta");
    if (epsilon < std::numeric_limits<float>::denorm_min() ||
        epsilon > std::numeric_limits<float>::max() || theta < 1.0) {
        throw std::runtime_error("Invalid RMSNorm epsilon or RoPE theta");
    }
    const std::size_t vocab = dimension(config, "vocab_size");
    std::optional<std::int32_t> eos_token_id;
    const auto eos = config.find("eos_token_id");
    if (eos != config.end() && !eos->second.is<picojson::null>()) {
        const double id = number(config, "eos_token_id");
        if (id < 0 || id >= static_cast<double>(vocab) ||
            id > std::numeric_limits<std::int32_t>::max() || std::floor(id) != id) {
            throw std::runtime_error("eos_token_id must be an integer inside the vocabulary");
        }
        eos_token_id = static_cast<std::int32_t>(id);
    }
    return {vocab, hidden, dimension(config, "intermediate_size"),
            dimension(config, "num_hidden_layers"), dimension(config, "max_position_embeddings"),
            {query_heads, kv_heads, head_dim, static_cast<float>(epsilon), theta}, eos_token_id};
}

std::vector<std::string_view> split(std::string_view text, char separator) {
    std::vector<std::string_view> result;
    auto end = text.find(separator);
    while (end != std::string_view::npos) {
        result.push_back(text.substr(0, end));
        text.remove_prefix(end + 1);
        end = text.find(separator);
    }
    result.push_back(text);
    return result;
}

std::size_t unsigned_number(std::string_view text, const std::string& label) {
    std::size_t value{};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
        throw std::runtime_error("Invalid integer in manifest: " + label);
    }
    return value;
}

bool is_hex(std::string_view text, std::size_t length) {
    return text.size() == length && std::all_of(text.begin(), text.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

struct TensorEntry {
    std::vector<std::size_t> shape;
    std::size_t offset;
    std::size_t bytes;
};

using Manifest = std::map<std::string, TensorEntry>;

Manifest read_manifest(const std::filesystem::path& path, std::size_t payload_size) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot open tensors.tsv");
    }
    std::string line;
    std::getline(input, line);
    const auto header = split(line, '\t');
    if (header.size() != 3 || header[0] != "# mini_llm_fp32_v1" ||
        !is_hex(header[1], 40) || !is_hex(header[2], 64)) {
        throw std::runtime_error("Unsupported manifest header");
    }
    if (!std::getline(input, line) || line != "name\tdtype\tshape\toffset_bytes\tsize_bytes") {
        throw std::runtime_error("Unexpected manifest columns");
    }

    Manifest entries;
    std::size_t next_offset = 0;
    while (std::getline(input, line)) {
        const auto columns = split(line, '\t');
        if (columns.size() != 5 || columns[0].empty() || columns[1] != "f32le") {
            throw std::runtime_error("Invalid manifest row or unsupported dtype");
        }
        const std::string name(columns[0]);
        const auto dims = split(columns[2], ',');
        if (dims.size() > 2) {
            throw std::runtime_error("Invalid rank for tensor: " + name);
        }
        std::vector<std::size_t> shape;
        std::size_t bytes = sizeof(float);
        for (const auto dim : dims) {
            const auto axis = unsigned_number(dim, name);
            if (axis == 0 || bytes > std::numeric_limits<std::size_t>::max() / axis) {
                throw std::runtime_error("Invalid shape for tensor: " + name);
            }
            shape.push_back(axis);
            bytes *= axis;
        }
        const auto offset = unsigned_number(columns[3], name);
        if (bytes != unsigned_number(columns[4], name) || offset != next_offset) {
            throw std::runtime_error("Invalid byte size or offset for tensor: " + name);
        }
        if (bytes > payload_size - next_offset) {
            throw std::runtime_error("Truncated weights.bin at tensor: " + name);
        }
        next_offset += bytes;
        if (!entries.emplace(name, TensorEntry{std::move(shape), offset, bytes}).second) {
            throw std::runtime_error("Duplicate tensor: " + name);
        }
    }
    if (!input.eof() || next_offset != payload_size) {
        throw std::runtime_error("Manifest does not cover exactly the bytes in weights.bin");
    }
    return entries;
}

} // namespace

LoadedModel load_model(const std::filesystem::path& directory) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                  "Weight loading requires IEEE 754 binary32");
    const std::uint32_t endian_test = 1;
    if (*reinterpret_cast<const unsigned char*>(&endian_test) != 1) {
        throw std::runtime_error("Weight loading requires a little-endian host");
    }

    const ModelShape shape = read_config(directory / "config.json");
    std::ifstream payload(directory / "weights.bin", std::ios::binary | std::ios::ate);
    if (!payload) {
        throw std::runtime_error("Cannot open weights.bin");
    }
    const std::streamoff end = payload.tellg();
    if (end < 0 || static_cast<std::uintmax_t>(end) > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error("Cannot determine weights.bin size");
    }
    auto entries = read_manifest(directory / "tensors.tsv", static_cast<std::size_t>(end));
    if (shape.layers > entries.size()) {
        throw std::runtime_error("Missing weights for configured layer count");
    }

    const auto read_tensor = [&](const std::string& name, std::vector<std::size_t> expected) {
        const auto found = entries.find(name);
        if (found == entries.end()) {
            throw std::runtime_error("Missing tensor: " + name);
        }
        const auto& entry = found->second;
        if (entry.shape != expected) {
            throw std::runtime_error("Unexpected shape for tensor: " + name);
        }
        if (entry.bytes > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
            throw std::runtime_error("Tensor too large to read: " + name);
        }
        std::vector<float> values(entry.bytes / sizeof(float));
        payload.seekg(static_cast<std::streamoff>(entry.offset));
        if (!payload.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(entry.bytes))) {
            throw std::runtime_error("Cannot read weights for tensor: " + name);
        }
        entries.erase(found);
        return Tensor(std::move(expected), std::move(values));
    };

    const auto h = shape.hidden;
    const auto f = shape.ffn;
    const auto kv = shape.block.kv_heads * shape.block.head_dim;
    Tensor embedding = read_tensor("model.embed_tokens.weight", {shape.vocab, h});
    std::vector<TransformerBlockWeights> layers;
    layers.reserve(shape.layers);
    for (std::size_t i = 0; i < shape.layers; ++i) {
        const std::string prefix = "model.layers." + std::to_string(i) + ".";
        layers.push_back({
            read_tensor(prefix + "input_layernorm.weight", {h}),
            read_tensor(prefix + "self_attn.q_proj.weight", {h, h}),
            read_tensor(prefix + "self_attn.k_proj.weight", {kv, h}),
            read_tensor(prefix + "self_attn.v_proj.weight", {kv, h}),
            read_tensor(prefix + "self_attn.o_proj.weight", {h, h}),
            read_tensor(prefix + "post_attention_layernorm.weight", {h}),
            read_tensor(prefix + "mlp.gate_proj.weight", {f, h}),
            read_tensor(prefix + "mlp.up_proj.weight", {f, h}),
            read_tensor(prefix + "mlp.down_proj.weight", {h, f})
        });
    }
    Tensor norm = read_tensor("model.norm.weight", {h});
    if (!entries.empty()) {
        throw std::runtime_error("Unexpected tensor: " + entries.begin()->first);
    }
    return {{std::move(embedding), std::move(layers), std::move(norm)},
            shape.block, shape.max_positions, shape.eos_token_id};
}
