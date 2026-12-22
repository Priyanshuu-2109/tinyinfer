#pragma once

#include <cstdint>
#include <fstream>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

// Minimal reader for the .npy files written by tools/reference/dump.py: format version 1,
// little-endian, C order, dtype given by the caller ("<f4" or "<i4").
template <typename T>
struct Npy {
    std::vector<int64_t> shape;
    std::vector<T> data;
};

template <typename T>
Npy<T> load_npy(const std::string& path, const std::string& dtype) {
    const auto fail = [&](const char* why) { throw std::runtime_error(path + ": " + why); };
    std::ifstream in(path, std::ios::binary);
    if (!in) fail("cannot open");
    char magic[8];
    uint16_t header_size = 0;
    in.read(magic, 8).read(reinterpret_cast<char*>(&header_size), 2);
    if (!in || std::string(magic, 6) != "\x93NUMPY" || magic[6] != 1) fail("not a v1 .npy file");
    std::string header(header_size, '\0');
    in.read(header.data(), header_size);
    if (header.find("'" + dtype + "'") == std::string::npos) fail("unexpected dtype");
    if (header.find("'fortran_order': False") == std::string::npos) fail("not C order");

    Npy<T> out;
    std::smatch shape;
    if (!std::regex_search(header, shape, std::regex(R"('shape': \(([^)]*)\))"))) fail("no shape");
    const std::string dims = shape[1];
    int64_t count = 1;
    const std::regex number(R"(\d+)");
    for (std::sregex_iterator it(dims.begin(), dims.end(), number), end; it != end; ++it) {
        out.shape.push_back(std::stoll(it->str()));
        count *= out.shape.back();
    }
    out.data.resize(count);
    const auto nbytes = static_cast<std::streamsize>(count * sizeof(T));
    in.read(reinterpret_cast<char*>(out.data.data()), nbytes);
    if (in.gcount() != nbytes) fail("truncated");
    return out;
}
