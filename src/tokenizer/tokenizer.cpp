#include "tokenizer/tokenizer.h"

#include <algorithm>
#include <climits>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

#include "tokenizer/unicode.h"

namespace tinyinfer {
namespace {

using nlohmann::json;

// The word-splitting regex this file implements by hand. Another model's regex must be rejected.
constexpr const char* kSplitRegex =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

// tokenizer.json stores token bytes as printable characters (the GPT-2 scheme): printable Latin-1
// bytes stand for themselves, the other 68 are mapped to U+0100, U+0101, ... in order.
std::unordered_map<uint32_t, uint8_t> printable_to_byte() {
    std::unordered_map<uint32_t, uint8_t> map;
    uint32_t next = 0x100;
    for (uint32_t b = 0; b < 256; ++b) {
        const bool printable =
            (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        map[printable ? b : next++] = static_cast<uint8_t>(b);
    }
    return map;
}

bool is_newline(uint32_t c) { return c == '\r' || c == '\n'; }

uint32_t lower_contraction(uint32_t c) {
    if (c == 0x17F) return 's';  // long s, equal to s under Unicode case folding
    return c >= 'A' && c <= 'Z' ? c + 32 : c;
}

// Length of the word starting at t[i], following kSplitRegex. The alternatives are tried in the
// regex's order, and the first that matches wins.
size_t word_length(const std::vector<uint32_t>& t, size_t i) {
    using unicode::is_letter;
    using unicode::is_number;
    using unicode::is_space;
    const size_t n = t.size();

    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (t[i] == '\'' && i + 1 < n) {
        const uint32_t a = lower_contraction(t[i + 1]);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        const uint32_t b = i + 2 < n ? lower_contraction(t[i + 2]) : 0;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    }

    // [^\r\n\p{L}\p{N}]?\p{L}+
    size_t j = i;
    if (!is_letter(t[j]) && !is_number(t[j]) && !is_newline(t[j])) ++j;
    if (j < n && is_letter(t[j])) {
        while (j < n && is_letter(t[j])) ++j;
        return j - i;
    }

    // \p{N}
    if (is_number(t[i])) return 1;

    //  ?[^\s\p{L}\p{N}]+[\r\n]*
    const auto is_symbol = [](uint32_t c) {
        return !is_space(c) && !is_letter(c) && !is_number(c);
    };
    j = t[i] == ' ' ? i + 1 : i;
    if (j < n && is_symbol(t[j])) {
        while (j < n && is_symbol(t[j])) ++j;
        while (j < n && is_newline(t[j])) ++j;
        return j - i;
    }

    // Only whitespace is left. \s*[\r\n]+ matches up to the last newline of the run.
    size_t end = i;
    while (end < n && is_space(t[end])) ++end;
    for (size_t k = end; k > i; --k)
        if (is_newline(t[k - 1])) return k - i;
    // \s+(?!\S) leaves the last space for the following word; \s+ takes what remains.
    if (end < n && end - i > 1) return end - i - 1;
    return end - i;
}

}  // namespace

Tokenizer::Tokenizer(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error(path + ": cannot open file");
    try {
        const json j = json::parse(file);
        const json& model = j.at("model");
        const json& split = j.at("pre_tokenizer").at("pretokenizers").at(0);
        if (model.at("type") != "BPE" || j.at("normalizer").at("type") != "NFC" ||
            split.at("pattern").at("Regex") != kSplitRegex)
            throw std::runtime_error("only the Qwen2 tokenizer configuration is supported");

        std::unordered_map<std::string, int32_t> id_of;  // by the file's printable spelling
        int32_t max_id = 0;
        for (const auto& [text, id] : model.at("vocab").items()) {
            id_of[text] = id.get<int32_t>();
            max_id = std::max(max_id, id.get<int32_t>());
        }
        for (const json& t : j.at("added_tokens")) {
            special_.emplace_back(t.at("content").get<std::string>(), t.at("id").get<int32_t>());
            max_id = std::max(max_id, special_.back().second);
        }

        const auto to_byte = printable_to_byte();
        bytes_of_.resize(max_id + 1);
        for (const auto& [text, id] : id_of)
            for (const uint32_t c : unicode::decode_utf8(text))
                bytes_of_[id].push_back(static_cast<char>(to_byte.at(c)));
        for (const auto& [text, id] : special_) bytes_of_[id] = text;
        for (const auto& [c, byte] : to_byte) {
            std::string spelling;
            unicode::append_utf8(c, spelling);
            byte_token_[byte] = id_of.at(spelling);
        }

        int32_t rank = 0;
        for (const json& m : model.at("merges")) {
            const auto text = m.get<std::string>();  // "left right"
            const size_t space = text.find(' ');
            const std::string left = text.substr(0, space), right = text.substr(space + 1);
            merges_[pair_key(id_of.at(left), id_of.at(right))] = {rank++, id_of.at(left + right)};
        }
    } catch (const std::exception& e) {
        throw std::runtime_error(path + ": " + e.what());
    }
}

void Tokenizer::encode_word(std::string_view bytes, std::vector<int32_t>& out) const {
    std::vector<int32_t> parts;
    for (const char b : bytes) parts.push_back(byte_token_[static_cast<uint8_t>(b)]);

    // Quadratic in the word length, which is fine: words are short.
    while (parts.size() > 1) {
        Merge best{INT_MAX, 0};
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            const auto it = merges_.find(pair_key(parts[i], parts[i + 1]));
            if (it != merges_.end() && it->second.rank < best.rank) best = it->second;
        }
        if (best.rank == INT_MAX) break;
        size_t kept = 0;
        for (size_t i = 0; i < parts.size(); ++i, ++kept) {
            const bool merge = i + 1 < parts.size() && [&] {
                const auto it = merges_.find(pair_key(parts[i], parts[i + 1]));
                return it != merges_.end() && it->second.rank == best.rank;
            }();
            parts[kept] = merge ? best.merged : parts[i];
            i += merge;
        }
        parts.resize(kept);
    }
    out.insert(out.end(), parts.begin(), parts.end());
}

void Tokenizer::encode_ordinary(std::string_view text, std::vector<int32_t>& out) const {
    const std::vector<uint32_t> t = unicode::nfc(unicode::decode_utf8(text));
    for (size_t i = 0; i < t.size();) {
        const size_t length = word_length(t, i);
        std::string word;
        for (size_t k = i; k < i + length; ++k) unicode::append_utf8(t[k], word);
        encode_word(word, out);
        i += length;
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<int32_t> out;
    size_t begin = 0;  // start of the ordinary text not yet encoded
    for (size_t i = 0; parse_special && i < text.size();) {
        const std::pair<std::string, int32_t>* match = nullptr;
        if (text[i] == '<')  // every special token starts with '<'
            for (const auto& s : special_)
                if (text.substr(i, s.first.size()) == s.first &&
                    (!match || s.first.size() > match->first.size()))
                    match = &s;
        if (!match) {
            ++i;
            continue;
        }
        encode_ordinary(text.substr(begin, i - begin), out);
        out.push_back(match->second);
        begin = i += match->first.size();
    }
    encode_ordinary(text.substr(begin), out);
    return out;
}

const std::string& Tokenizer::token_bytes(int32_t id) const {
    // The model's vocabulary is padded beyond the tokenizer's; the extra ids stand for nothing.
    static const std::string empty;
    return id >= 0 && id < static_cast<int32_t>(bytes_of_.size()) ? bytes_of_[id] : empty;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (const int32_t id : ids) out += token_bytes(id);
    return out;
}

int32_t Tokenizer::special(const std::string& content) const {
    for (const auto& [text, id] : special_)
        if (text == content) return id;
    throw std::runtime_error("tokenizer has no special token " + content);
}

std::vector<int32_t> encode_chat(const Tokenizer& tokenizer,
                                 const std::vector<ChatMessage>& messages) {
    const int32_t start = tokenizer.special("<|im_start|>"), end = tokenizer.special("<|im_end|>");
    std::vector<int32_t> out;
    const auto append = [&](const std::string& text) {
        const auto ids = tokenizer.encode(text, /*parse_special=*/false);
        out.insert(out.end(), ids.begin(), ids.end());
    };
    const auto add = [&](const ChatMessage& m) {
        out.push_back(start);
        append(m.role + "\n" + m.content);
        out.push_back(end);
        append("\n");
    };
    if (messages.empty() || messages.front().role != "system")
        add({"system", "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."});
    for (const ChatMessage& m : messages) add(m);
    out.push_back(start);
    append("assistant\n");
    return out;
}

}  // namespace tinyinfer
