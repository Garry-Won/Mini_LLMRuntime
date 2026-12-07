#include "tokenizer.hpp"

#include "picojson.h"

#define PCRE2_CODE_UNIT_WIDTH 8
#include "pcre2.h"

#include <array>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace {

using Id = std::int32_t;
using Json = picojson::value;
using Object = picojson::object;
using Array = picojson::array;

template <typename T>
const T& checked(const Json& value, const std::string& name) {
    if (!value.is<T>()) {
        throw std::runtime_error("Invalid tokenizer field: " + name);
    }
    return value.get<T>();
}

const Json& field(const Object& object, const std::string& name) {
    const auto entry = object.find(name);
    if (entry == object.end()) {
        throw std::runtime_error("Missing tokenizer field: " + name);
    }
    return entry->second;
}

void require_type(const Object& object, const char* type) {
    if (checked<std::string>(field(object, "type"), "type") != type) {
        throw std::runtime_error(std::string("Expected tokenizer type: ") + type);
    }
}

void require_flag(const Object& object, const char* name, bool expected) {
    if (checked<bool>(field(object, name), name) != expected) {
        throw std::runtime_error(std::string("Unsupported tokenizer flag: ") + name);
    }
}

void require_null(const Object& object, const char* name) {
    if (!field(object, name).is<picojson::null>()) {
        throw std::runtime_error(std::string("Unsupported tokenizer field: ") + name);
    }
}

Id json_id(const Json& value) {
    const double number = checked<double>(value, "token ID");
    if (!(number >= 0 && number <= std::numeric_limits<Id>::max()) || std::floor(number) != number) {
        throw std::runtime_error("Invalid tokenizer ID");
    }
    return static_cast<Id>(number);
}

Json read_tokenizer(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open tokenizer: " + path.string());
    }
    const std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    Json value;
    std::string error;
    const auto end = picojson::parse(value, bytes.begin(), bytes.end(), &error);
    if (!error.empty() || bytes.find_first_not_of(" \t\r\n", end - bytes.begin()) != std::string::npos) {
        throw std::runtime_error("Invalid tokenizer JSON: " + path.string());
    }
    return value;
}

class Regex {
public:
    explicit Regex(const char* pattern) : code_(nullptr, pcre2_code_free) {
        int error = 0;
        PCRE2_SIZE error_offset = 0;
        code_.reset(pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern), PCRE2_ZERO_TERMINATED,
                                  PCRE2_UTF | PCRE2_UCP, &error, &error_offset, nullptr));
        if (!code_) {
            throw std::runtime_error("Cannot compile tokenizer regex: " + std::to_string(error));
        }
    }

    template <typename Consumer>
    void split(std::string_view text, Consumer consume) const {
        if (text.empty()) {
            return;
        }
        std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> match(
            pcre2_match_data_create_from_pattern(code_.get(), nullptr), pcre2_match_data_free);
        if (!match) {
            throw std::bad_alloc();
        }
        std::size_t offset = 0;
        while (offset < text.size()) {
            const auto flags = PCRE2_ANCHORED | (offset == 0 ? 0u : PCRE2_NO_UTF_CHECK);
            const int result = pcre2_match(code_.get(), reinterpret_cast<PCRE2_SPTR>(text.data()), text.size(),
                                           offset, flags, match.get(), nullptr);
            if (result < 0) {
                throw std::invalid_argument("Cannot pre-tokenize UTF-8 text: " + std::to_string(result));
            }
            const auto* span = pcre2_get_ovector_pointer(match.get());
            consume(text.substr(offset, span[1] - offset));
            offset = span[1];
        }
    }

private:
    std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> code_;
};

std::array<std::string, 256> byte_alphabet() {
    std::array<std::string, 256> alphabet;
    unsigned int next = 256;
    for (unsigned int byte = 0; byte < alphabet.size(); ++byte) {
        const bool kept = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                          (byte >= 174 && byte <= 255);
        const unsigned int symbol = kept ? byte : next++;
        if (symbol < 128) {
            alphabet[byte].push_back(static_cast<char>(symbol));
        } else {
            alphabet[byte].push_back(static_cast<char>(0xc0 | (symbol >> 6)));
            alphabet[byte].push_back(static_cast<char>(0x80 | (symbol & 0x3f)));
        }
    }
    return alphabet;
}

std::string utf8_lossy(std::string_view bytes) {
    std::string text;
    text.reserve(bytes.size());
    for (std::size_t pos = 0; pos < bytes.size();) {
        const auto lead = static_cast<unsigned char>(bytes[pos]);
        const int width = lead < 0x80 ? 1 : (lead >= 0xc2 && lead <= 0xdf ? 2 :
                          (lead >= 0xe0 && lead <= 0xef ? 3 : (lead >= 0xf0 && lead <= 0xf4 ? 4 : 0)));
        int length = 1;
        while (length < width && pos + length < bytes.size()) {
            const auto byte = static_cast<unsigned char>(bytes[pos + length]);
            if (byte < 0x80 || byte > 0xbf ||
                (length == 1 && ((lead == 0xe0 && byte < 0xa0) || (lead == 0xed && byte > 0x9f) ||
                                 (lead == 0xf0 && byte < 0x90) || (lead == 0xf4 && byte > 0x8f)))) {
                break;
            }
            ++length;
        }
        if (length == width) {
            text.append(bytes.substr(pos, length));
        } else {
            text += "\xef\xbf\xbd";
        }
        pos += length;
    }
    return text;
}

std::uint64_t pair_key(Id left, Id right) {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
}

} // namespace

struct SmolTokenizer::Impl {
    struct Entry {
        std::string bytes;
        bool special = false;
    };
    struct Merge {
        std::size_t rank;
        Id id;
    };

    Regex digits{R"(\p{N}|[^\p{N}]+)"};
    Regex byte_level{R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)"};
    std::vector<Entry> vocab;
    std::array<Id, 256> byte_ids;
    std::unordered_map<std::uint64_t, Merge> merges;
    std::vector<std::pair<std::string, Id>> specials;
    Id eos = -1;

    explicit Impl(const std::filesystem::path& path) {
        const Json json = read_tokenizer(path);
        const auto& root = checked<Object>(json, "root");
        for (const char* name : {"normalizer", "post_processor", "padding", "truncation"}) {
            require_null(root, name);
        }
        const auto& pre = checked<Object>(field(root, "pre_tokenizer"), "pre_tokenizer");
        require_type(pre, "Sequence");
        const auto& stages = checked<Array>(field(pre, "pretokenizers"), "pretokenizers");
        if (stages.size() != 2) {
            throw std::runtime_error("Expected Digits and ByteLevel pre-tokenizers");
        }
        const auto& digit_stage = checked<Object>(stages[0], "Digits");
        require_type(digit_stage, "Digits");
        require_flag(digit_stage, "individual_digits", true);
        const auto& byte_stage = checked<Object>(stages[1], "ByteLevel");
        require_type(byte_stage, "ByteLevel");
        require_flag(byte_stage, "add_prefix_space", false);
        require_flag(byte_stage, "use_regex", true);
        require_type(checked<Object>(field(root, "decoder"), "decoder"), "ByteLevel");

        const auto& model = checked<Object>(field(root, "model"), "model");
        require_type(model, "BPE");
        for (const char* name : {"dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix"}) {
            require_null(model, name);
        }
        for (const char* name : {"fuse_unk", "byte_fallback", "ignore_merges"}) {
            require_flag(model, name, false);
        }

        const auto& symbols = checked<Object>(field(model, "vocab"), "vocab");
        vocab.resize(symbols.size());
        const auto lookup = [&symbols](const std::string& symbol) {
            return json_id(field(symbols, symbol));
        };
        for (const auto& [name, value] : symbols) {
            const auto id = json_id(value);
            if (name.empty() || static_cast<std::size_t>(id) >= vocab.size() || !vocab[id].bytes.empty()) {
                throw std::runtime_error("Tokenizer vocabulary requires unique contiguous IDs");
            }
            vocab[id].bytes = name;
        }

        const auto& added = checked<Array>(field(root, "added_tokens"), "added_tokens");
        for (const auto& item : added) {
            const auto& token = checked<Object>(item, "added token");
            require_flag(token, "special", true);
            for (const char* name : {"single_word", "lstrip", "rstrip", "normalized"}) {
                require_flag(token, name, false);
            }
            const auto& content = checked<std::string>(field(token, "content"), "content");
            const Id id = lookup(content);
            if (json_id(field(token, "id")) != id || vocab[id].special) {
                throw std::runtime_error("Invalid added token ID: " + content);
            }
            vocab[id].special = true;
            specials.emplace_back(content, id);
            if (content == "<|endoftext|>") {
                eos = id;
            }
        }
        if (eos < 0) {
            throw std::runtime_error("Missing <|endoftext|> special token");
        }

        std::unordered_map<std::string, unsigned char> reverse;
        const auto alphabet = byte_alphabet();
        byte_ids.fill(-1);
        for (unsigned int byte = 0; byte < alphabet.size(); ++byte) {
            reverse.emplace(alphabet[byte], static_cast<unsigned char>(byte));
            const auto symbol = symbols.find(alphabet[byte]);
            if (symbol != symbols.end()) {
                byte_ids[byte] = json_id(symbol->second);
            }
        }
        for (auto& entry : vocab) {
            std::string bytes;
            for (std::size_t pos = 0; pos < entry.bytes.size();) {
                const auto width = static_cast<unsigned char>(entry.bytes[pos]) < 128 ? 1u : 2u;
                const auto byte = reverse.find(entry.bytes.substr(pos, width));
                if (byte == reverse.end()) {
                    if (entry.special) {
                        bytes = entry.bytes;
                        break;
                    }
                    throw std::runtime_error("Unknown ByteLevel alphabet symbol");
                }
                bytes.push_back(static_cast<char>(byte->second));
                pos += width;
            }
            entry.bytes = std::move(bytes);
        }

        const auto& rules = checked<Array>(field(model, "merges"), "merges");
        merges.reserve(rules.size());
        for (std::size_t rank = 0; rank < rules.size(); ++rank) {
            std::string left;
            std::string right;
            if (rules[rank].is<std::string>()) {
                const auto& rule = rules[rank].get<std::string>();
                const auto space = rule.find(' ');
                if (space == std::string::npos || rule.find(' ', space + 1) != std::string::npos) {
                    throw std::runtime_error("Invalid BPE merge rule");
                }
                left = rule.substr(0, space);
                right = rule.substr(space + 1);
            } else {
                const auto& rule = checked<Array>(rules[rank], "merge rule");
                if (rule.size() != 2) {
                    throw std::runtime_error("Invalid BPE merge rule");
                }
                left = checked<std::string>(rule[0], "merge left");
                right = checked<std::string>(rule[1], "merge right");
            }
            if (!merges.emplace(pair_key(lookup(left), lookup(right)), Merge{rank, lookup(left + right)}).second) {
                throw std::runtime_error("Duplicate BPE merge rule");
            }
        }
    }

    void encode_piece(std::string_view piece, std::vector<Id>& output) const {
        std::vector<Id> ids;
        ids.reserve(piece.size());
        for (const unsigned char byte : piece) {
            if (byte_ids[byte] >= 0) {
                ids.push_back(byte_ids[byte]);
            }
        }
        while (ids.size() > 1) {
            const Merge* best = nullptr;
            std::size_t position = 0;
            for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
                const auto candidate = merges.find(pair_key(ids[i], ids[i + 1]));
                if (candidate != merges.end() && (!best || candidate->second.rank < best->rank)) {
                    best = &candidate->second;
                    position = i;
                }
            }
            if (!best) {
                break;
            }
            ids[position] = best->id;
            ids.erase(ids.begin() + position + 1);
        }
        output.insert(output.end(), ids.begin(), ids.end());
    }
};

SmolTokenizer::SmolTokenizer(const std::filesystem::path& path) : impl_(std::make_unique<Impl>(path)) {}
SmolTokenizer::~SmolTokenizer() = default;

std::vector<Id> SmolTokenizer::encode(std::string_view text) const {
    std::vector<Id> ids;
    while (!text.empty()) {
        const std::pair<std::string, Id>* next = nullptr;
        auto position = text.size();
        for (const auto& token : impl_->specials) {
            const auto match = text.find(token.first);
            if (match < position || (match == position && next && token.first.size() > next->first.size())) {
                position = match;
                next = &token;
            }
        }
        impl_->digits.split(text.substr(0, position), [&](std::string_view part) {
            impl_->byte_level.split(part, [&](std::string_view piece) { impl_->encode_piece(piece, ids); });
        });
        if (!next) {
            break;
        }
        ids.push_back(next->second);
        text.remove_prefix(position + next->first.size());
    }
    return ids;
}

std::string SmolTokenizer::decode(const std::vector<Id>& ids, bool skip_special_tokens) const {
    std::string bytes;
    for (const auto id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= impl_->vocab.size()) {
            throw std::out_of_range("ID is outside tokenizer vocabulary: " + std::to_string(id));
        }
        const auto& entry = impl_->vocab[id];
        if (!skip_special_tokens || !entry.special) {
            bytes += entry.bytes;
        }
    }
    return utf8_lossy(bytes);
}

std::size_t SmolTokenizer::vocab_size() const { return impl_->vocab.size(); }
Id SmolTokenizer::eos_token_id() const { return impl_->eos; }
