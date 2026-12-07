#include "model_loader.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

struct Fixture {
    std::filesystem::path path;

    Fixture() {
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("mini_llm_loader_" + std::to_string(nonce));
        if (!std::filesystem::create_directory(path)) {
            throw std::runtime_error("Cannot create test directory");
        }
    }

    ~Fixture() {
        std::error_code ignored;
        for (const auto* name : {"config.json", "tensors.tsv", "weights.bin"}) {
            std::filesystem::remove(path / name, ignored);
        }
        std::filesystem::remove(path, ignored);
    }
};

void write_fixture(const std::filesystem::path& directory, bool include_norm = true,
                   bool wrong_shape = false) {
    struct Row {
        const char* name;
        const char* dims;
        std::size_t count;
    };
    const Row rows[] = {
        {"model.embed_tokens.weight", wrong_shape ? "2,3" : "3,2", 6},
        {"model.layers.0.input_layernorm.weight", "2", 2},
        {"model.layers.0.self_attn.q_proj.weight", "2,2", 4},
        {"model.layers.0.self_attn.k_proj.weight", "2,2", 4},
        {"model.layers.0.self_attn.v_proj.weight", "2,2", 4},
        {"model.layers.0.self_attn.o_proj.weight", "2,2", 4},
        {"model.layers.0.post_attention_layernorm.weight", "2", 2},
        {"model.layers.0.mlp.gate_proj.weight", "3,2", 6},
        {"model.layers.0.mlp.up_proj.weight", "3,2", 6},
        {"model.layers.0.mlp.down_proj.weight", "2,3", 6},
        {"model.norm.weight", "2", 2}
    };
    std::ofstream config(directory / "config.json");
    config << R"({
        "model_type":"llama", "hidden_act":"silu", "tie_word_embeddings":true,
        "hidden_size":2, "num_attention_heads":1, "num_key_value_heads":1,
        "vocab_size":3, "intermediate_size":3, "num_hidden_layers":1,
        "max_position_embeddings":16, "rms_norm_eps":1e-5, "rope_theta":100000, "eos_token_id":0
    })";
    std::ofstream manifest(directory / "tensors.tsv", std::ios::binary);
    manifest << "# mini_llm_fp32_v1\t" << std::string(40, '0') << '\t' << std::string(64, '0')
             << "\nname\tdtype\tshape\toffset_bytes\tsize_bytes\n";
    std::ofstream weights(directory / "weights.bin", std::ios::binary);
    std::size_t offset = 0;
    float value = 1.0f;
    for (const auto& row : rows) {
        if (!include_norm && std::string_view(row.name) == "model.norm.weight") {
            break;
        }
        const auto bytes = row.count * sizeof(float);
        manifest << row.name << "\tf32le\t" << row.dims << '\t' << offset << '\t' << bytes << '\n';
        for (std::size_t index = 0; index < row.count; ++index) {
            weights.write(reinterpret_cast<const char*>(&value), sizeof(value));
            value += 1.0f;
        }
        offset += bytes;
    }
    if (!config || !manifest || !weights) {
        throw std::runtime_error("Cannot write loader fixture");
    }
}

void expect_error(const std::filesystem::path& directory, std::string_view expected) {
    try {
        static_cast<void>(load_model(directory));
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()).find(expected) != std::string_view::npos) {
            return;
        }
        throw;
    }
    throw std::runtime_error("Expected loading error: " + std::string(expected));
}

void test_loading() {
    const Fixture fixture;
    write_fixture(fixture.path);
    const auto model = load_model(fixture.path);
    if (model.weights.layers.size() != 1 || model.config.head_dim != 2 || model.max_positions != 16 ||
        model.eos_token_id != 0 ||
        model.weights.token_embedding.at({2, 1}) != 6.0f ||
        model.weights.layers[0].down.at({1, 2}) != 44.0f || model.weights.final_norm.at({1}) != 46.0f) {
        throw std::runtime_error("Loaded fixture does not match the expected model");
    }

    const auto path = fixture.path / "weights.bin";
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - sizeof(float));
    expect_error(fixture.path, "Truncated weights.bin at tensor: model.norm.weight");
    write_fixture(fixture.path, false);
    expect_error(fixture.path, "Missing tensor: model.norm.weight");
    write_fixture(fixture.path, true, true);
    expect_error(fixture.path, "Unexpected shape for tensor: model.embed_tokens.weight");
}

void print_samples(const std::string& name, const Tensor& tensor) {
    std::cout << name << '\t' << tensor.numel();
    for (const auto index : {std::size_t{0}, tensor.numel() / 2, tensor.numel() - 1}) {
        std::uint32_t bits;
        std::memcpy(&bits, tensor.data() + index, sizeof(bits));
        std::cout << '\t' << bits;
    }
    std::cout << '\n';
}

void sample_model(const std::filesystem::path& directory) {
    const auto model = load_model(directory);
    print_samples("model.embed_tokens.weight", model.weights.token_embedding);
    for (std::size_t i = 0; i < model.weights.layers.size(); ++i) {
        const auto& layer = model.weights.layers[i];
        const std::string prefix = "model.layers." + std::to_string(i) + ".";
        print_samples(prefix + "input_layernorm.weight", layer.attention_norm);
        print_samples(prefix + "self_attn.q_proj.weight", layer.query);
        print_samples(prefix + "self_attn.k_proj.weight", layer.key);
        print_samples(prefix + "self_attn.v_proj.weight", layer.value);
        print_samples(prefix + "self_attn.o_proj.weight", layer.attention_out);
        print_samples(prefix + "post_attention_layernorm.weight", layer.ffn_norm);
        print_samples(prefix + "mlp.gate_proj.weight", layer.gate);
        print_samples(prefix + "mlp.up_proj.weight", layer.up);
        print_samples(prefix + "mlp.down_proj.weight", layer.down);
    }
    print_samples("model.norm.weight", model.weights.final_norm);
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--sample") {
            sample_model(argv[2]);
        } else if (argc == 1) {
            test_loading();
            std::cout << "model loading ok\n";
        } else {
            throw std::runtime_error("Usage: model_loader_test [--sample model_directory]");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
