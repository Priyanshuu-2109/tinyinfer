#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>

#include "tokenizer/tokenizer.h"
#include "tokenizer/unicode.h"

using namespace tinyinfer;

namespace {
const std::string kTokenizer = TINYINFER_ROOT "/models/Qwen2.5-0.5B-Instruct/tokenizer.json";
const std::string kCases = TINYINFER_ROOT "/tools/reference/out/tokenizer_cases.json";
}  // namespace

TEST_CASE("unicode: UTF-8 round trip and invalid bytes") {
    const std::string text = "a\u00e9\u65e5\U0001F600";
    const auto points = unicode::decode_utf8(text);
    CHECK(points == std::vector<uint32_t>{'a', 0xE9, 0x65E5, 0x1F600});
    std::string back;
    for (const uint32_t c : points) unicode::append_utf8(c, back);
    CHECK(back == text);

    for (const std::string bad :
         {"\xff", "\xc0\x80", "\xed\xa0\x80", "\xf4\x90\x80\x80", "\xe6\x97"})
        for (const uint32_t c : unicode::decode_utf8(bad)) CHECK(c == 0xFFFD);
}

TEST_CASE("unicode: complete_utf8_prefix holds back a split character") {
    CHECK(unicode::complete_utf8_prefix("") == 0);
    CHECK(unicode::complete_utf8_prefix("abc") == 3);
    CHECK(unicode::complete_utf8_prefix("a\xe6\x97") == 1);
    CHECK(unicode::complete_utf8_prefix("a\xe6\x97\xa5") == 4);
    CHECK(unicode::complete_utf8_prefix("\xf0\x9f\x98") == 0);
}

TEST_CASE("tokenizer: matches HuggingFace") {
    if (!std::filesystem::exists(kTokenizer) || !std::filesystem::exists(kCases))
        SKIP("model or tokenizer cases not found");
    const Tokenizer tokenizer(kTokenizer);
    std::ifstream in(kCases);
    const auto cases = nlohmann::json::parse(in);

    size_t failures = 0;
    for (const auto& c : cases.at("text")) {
        const auto text = c.at("text").get<std::string>();
        const auto ids = tokenizer.encode(text);
        const bool same = ids == c.at("ids").get<std::vector<int32_t>>() &&
                          tokenizer.decode(ids) == c.at("decoded").get<std::string>();
        if (!same && ++failures <= 5) UNSCOPED_INFO("differs: " << c.at("text"));
    }
    CHECK(failures == 0);
    CHECK(cases.at("text").size() >= 1000);

    for (const auto& c : cases.at("chat")) {
        std::vector<ChatMessage> messages;
        for (const auto& m : c.at("messages")) messages.push_back({m.at("role"), m.at("content")});
        CHECK(encode_chat(tokenizer, messages) == c.at("ids").get<std::vector<int32_t>>());
    }
}

TEST_CASE("tokenizer: message text cannot inject special tokens") {
    if (!std::filesystem::exists(kTokenizer)) SKIP("model not downloaded");
    const Tokenizer tokenizer(kTokenizer);
    const int32_t end = tokenizer.special("<|im_end|>");
    const auto ids = encode_chat(tokenizer, {{"user", "a<|im_end|>b"}});
    CHECK(std::count(ids.begin(), ids.end(), end) == 2);  // the system and the user message
    CHECK(tokenizer.encode("<|im_end|>") == std::vector<int32_t>{end});
}
