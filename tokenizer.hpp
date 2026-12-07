#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

class SmolTokenizer {
public:
    explicit SmolTokenizer(const std::filesystem::path& tokenizer_json);
    ~SmolTokenizer();

    std::vector<std::int32_t> encode(std::string_view text) const;
    std::string decode(const std::vector<std::int32_t>& ids, bool skip_special_tokens = false) const;
    std::size_t vocab_size() const;
    std::int32_t eos_token_id() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
