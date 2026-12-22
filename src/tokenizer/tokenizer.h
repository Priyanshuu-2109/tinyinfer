#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tinyinfer {

// Byte-level BPE tokenizer, loaded from a HuggingFace tokenizer.json with Qwen2's configuration.
//
// Encoding: split out special tokens -> NFC -> split into words (the GPT-style regex) -> turn each
// word into bytes -> repeatedly merge the adjacent pair with the lowest merge rank.
class Tokenizer {
  public:
    explicit Tokenizer(const std::string& tokenizer_json_path);

    // Special tokens written out in the text (such as <|im_start|>) become their single id, unless
    // parse_special is false, which treats them as ordinary characters (for untrusted user text).
    std::vector<int32_t> encode(std::string_view text, bool parse_special = true) const;

    // Bytes of one token. Not necessarily valid UTF-8 alone: a character can span several tokens.
    const std::string& token_bytes(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    // Id of a special token; throws if the vocabulary does not have it.
    int32_t special(const std::string& content) const;

  private:
    struct Merge {
        int32_t rank;
        int32_t merged;
    };
    static uint64_t pair_key(int32_t a, int32_t b) {
        return static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32 | static_cast<uint32_t>(b);
    }
    void encode_ordinary(std::string_view text, std::vector<int32_t>& out) const;
    void encode_word(std::string_view bytes, std::vector<int32_t>& out) const;

    std::vector<std::string> bytes_of_;  // token id -> bytes
    std::array<int32_t, 256> byte_token_{};
    std::unordered_map<uint64_t, Merge> merges_;  // (left id, right id) -> merge
    std::vector<std::pair<std::string, int32_t>> special_;
};

struct ChatMessage {
    std::string role;  // "system", "user" or "assistant"
    std::string content;
};

// Token ids for a conversation in Qwen's chat format, ending where the assistant should start
// speaking. A default system message is added if the first message is not one. Message contents
// cannot inject special tokens.
std::vector<int32_t> encode_chat(const Tokenizer& tokenizer,
                                 const std::vector<ChatMessage>& messages);

}  // namespace tinyinfer
