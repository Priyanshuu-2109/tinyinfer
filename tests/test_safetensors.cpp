#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cstring>

#include "model/safetensors.h"
#include "temp_file.h"

using Catch::Matchers::ContainsSubstring;
using tinyinfer::DType;
using tinyinfer::SafeTensors;

namespace {

// Assembles a file by hand, padding the header to 8 bytes as the real writer does.
std::string make_file(std::string header, const std::string& data) {
    while (header.size() % 8) header += ' ';
    const uint64_t n = header.size();
    std::string out(sizeof(n), '\0');
    std::memcpy(out.data(), &n, sizeof(n));
    return out + header + data;
}

std::string two_floats() {
    const float v[2] = {1.5f, -2.0f};
    return std::string(reinterpret_cast<const char*>(v), sizeof(v));
}

}  // namespace

TEST_CASE("safetensors: reads names, shapes and bytes") {
    const TempFile f(make_file(
        R"({"__metadata__":{"format":"pt"},
            "a":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]},
            "b":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]}})",
        two_floats() + std::string("\x80\x3f\x00\xc0", 4)));
    const SafeTensors st(f.path());
    REQUIRE(st.tensors().size() == 2);

    const auto& a = st.get("a");
    CHECK(a.dtype == DType::F32);
    CHECK(a.shape == std::vector<int64_t>{1, 2});
    CHECK(a.numel() == 2);
    const auto* av = reinterpret_cast<const float*>(a.data);
    CHECK(av[0] == 1.5f);
    CHECK(av[1] == -2.0f);

    const auto& b = st.get("b");
    CHECK(b.dtype == DType::BF16);
    const auto* bv = reinterpret_cast<const uint16_t*>(b.data);
    CHECK(bv[0] == 0x3f80);  // 1.0 in BF16
    CHECK(bv[1] == 0xc000);  // -2.0 in BF16

    CHECK_THROWS_WITH(st.get("missing"), ContainsSubstring("missing"));
}

TEST_CASE("safetensors: rejects malformed files") {
    std::string contents, expected;
    SECTION("empty") { expected = "empty"; }
    SECTION("shorter than the length prefix") {
        contents = "abc";
        expected = "too small";
    }
    SECTION("header length past end of file") {
        contents = std::string(8, '\xff') + "{}";
        expected = "header length";
    }
    SECTION("header is not JSON") {
        contents = make_file("not json", "");
        expected = "invalid header";
    }
    SECTION("truncated data") {
        contents = make_file(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})", "1234");
        expected = "outside the file";
    }
    SECTION("shape disagrees with offsets") {
        contents =
            make_file(R"({"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}})", two_floats());
        expected = "disagree";
    }
    SECTION("negative offset") {
        contents =
            make_file(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[-8,0]}})", two_floats());
        expected = "non-negative";
    }
    SECTION("shape product overflows") {
        contents = make_file(
            R"({"a":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,0]}})", "");
        expected = "overflow";
    }
    SECTION("misaligned data") {
        contents = make_file(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}})", "123456");
        expected = "misaligned";
    }
    SECTION("unsupported dtype") {
        contents =
            make_file(R"({"a":{"dtype":"I64","shape":[1],"data_offsets":[0,8]}})", two_floats());
        expected = "unsupported dtype";
    }
    const TempFile f(contents);
    CHECK_THROWS_WITH(SafeTensors(f.path()), ContainsSubstring(expected));
}
