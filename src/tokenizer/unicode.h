#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tinyinfer::unicode {

// Decodes UTF-8. Invalid bytes become U+FFFD.
std::vector<uint32_t> decode_utf8(std::string_view text);
void append_utf8(uint32_t code_point, std::string& out);

bool is_letter(uint32_t c);  // \p{L}
bool is_number(uint32_t c);  // \p{N}
bool is_space(uint32_t c);   // \s

// Canonical composition (NFC): "e" + combining acute becomes the single code point "é".
std::vector<uint32_t> nfc(const std::vector<uint32_t>& text);

// Length of the longest prefix of `bytes` that does not end in the middle of a UTF-8 character.
size_t complete_utf8_prefix(std::string_view bytes);

}  // namespace tinyinfer::unicode
