#include "tokenizer.hpp"

#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {

constexpr char hex_digits[] = "0123456789abcdef";

std::string from_hex(const std::string& hex) {
    if (hex.size() % 2 != 0) {
        throw std::invalid_argument("Expected an even number of hexadecimal digits");
    }
    std::string bytes;
    for (std::size_t i = 0; i < hex.size(); i += 2) {
        const auto high = std::string_view(hex_digits).find(hex[i]);
        const auto low = std::string_view(hex_digits).find(hex[i + 1]);
        if (high == std::string_view::npos || low == std::string_view::npos) {
            throw std::invalid_argument("Invalid hexadecimal digit");
        }
        bytes.push_back(static_cast<char>(high * 16 + low));
    }
    return bytes;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: tokenizer_probe <tokenizer.json>\n";
        return 1;
    }
    try {
        const SmolTokenizer tokenizer(argv[1]);
        std::string line;
        while (std::getline(std::cin, line)) {
            std::istringstream input(line);
            char operation = '\0';
            input >> operation;
            if (operation == 'E') {
                std::string hex;
                input >> hex;
                for (const auto id : tokenizer.encode(from_hex(hex))) {
                    std::cout << id << ' ';
                }
            } else if (operation == 'D') {
                int skip = 0;
                if (!(input >> skip) || (skip != 0 && skip != 1)) {
                    throw std::invalid_argument("Expected a 0 or 1 skip-special flag");
                }
                std::vector<std::int32_t> ids;
                std::int32_t id = 0;
                while (input >> id) {
                    ids.push_back(id);
                }
                for (const unsigned char byte : tokenizer.decode(ids, skip == 1)) {
                    std::cout << hex_digits[byte >> 4] << hex_digits[byte & 0xf];
                }
            } else {
                throw std::invalid_argument("Unknown tokenizer probe operation");
            }
            std::cout << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
