#include "tokenizer/unicode.h"

#include <algorithm>
#include <iterator>

namespace tinyinfer::unicode {
namespace {

struct Range {
    uint32_t first, last;
};
struct CombiningRange {
    uint32_t first, last;
    uint8_t combining_class;
};
struct Decomposition {
    uint32_t code_point;
    uint32_t to[4];  // zero-padded, fully decomposed
};
struct Composition {
    uint32_t first, second, composed;
};

#include "tokenizer/unicode_tables.inc"

// All range tables are sorted and disjoint. Returns the range containing c, or nullptr.
template <typename R, size_t N>
const R* find_range(const R (&table)[N], uint32_t c) {
    const R* it = std::upper_bound(std::begin(table), std::end(table), c,
                                   [](uint32_t value, const R& r) { return value < r.first; });
    if (it == std::begin(table)) return nullptr;
    --it;
    return c <= it->last ? it : nullptr;
}

uint8_t combining_class(uint32_t c) {
    const CombiningRange* r = find_range(kCombining, c);
    return r ? r->combining_class : 0;
}

// Hangul syllables are laid out so that (de)composition is arithmetic (Unicode standard, 3.12).
constexpr uint32_t kSBase = 0xAC00, kLBase = 0x1100, kVBase = 0x1161, kTBase = 0x11A7;
constexpr uint32_t kLCount = 19, kVCount = 21, kTCount = 28;
constexpr uint32_t kSCount = kLCount * kVCount * kTCount;

void decompose(uint32_t c, std::vector<uint32_t>& out) {
    if (c < 0xC0) {  // no decompositions below this point
        out.push_back(c);
        return;
    }
    if (c - kSBase < kSCount) {
        const uint32_t s = c - kSBase;
        out.push_back(kLBase + s / (kVCount * kTCount));
        out.push_back(kVBase + s % (kVCount * kTCount) / kTCount);
        if (s % kTCount) out.push_back(kTBase + s % kTCount);
        return;
    }
    const auto* it =
        std::lower_bound(std::begin(kDecompositions), std::end(kDecompositions), c,
                         [](const Decomposition& d, uint32_t v) { return d.code_point < v; });
    if (it == std::end(kDecompositions) || it->code_point != c) {
        out.push_back(c);
        return;
    }
    for (const uint32_t part : it->to)
        if (part) out.push_back(part);
}

// The single code point for the pair (a, b), or 0.
uint32_t compose(uint32_t a, uint32_t b) {
    if (a - kLBase < kLCount && b - kVBase < kVCount)
        return kSBase + ((a - kLBase) * kVCount + (b - kVBase)) * kTCount;
    if (a - kSBase < kSCount && (a - kSBase) % kTCount == 0 && b > kTBase && b < kTBase + kTCount)
        return a + (b - kTBase);
    const auto* it = std::lower_bound(std::begin(kCompositions), std::end(kCompositions), b,
                                      [a](const Composition& c, uint32_t v) {
                                          return c.first != a ? c.first < a : c.second < v;
                                      });
    return it != std::end(kCompositions) && it->first == a && it->second == b ? it->composed : 0;
}

}  // namespace

std::vector<uint32_t> decode_utf8(std::string_view text) {
    std::vector<uint32_t> out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        const auto lead = static_cast<uint8_t>(text[i]);
        int extra = 0;
        uint32_t c = lead, smallest = 0;
        if (lead < 0x80) {
        } else if (lead >= 0xC2 && lead < 0xE0) {
            extra = 1, c = lead & 0x1F, smallest = 0x80;
        } else if (lead >= 0xE0 && lead < 0xF0) {
            extra = 2, c = lead & 0x0F, smallest = 0x800;
        } else if (lead >= 0xF0 && lead < 0xF5) {
            extra = 3, c = lead & 0x07, smallest = 0x10000;
        } else {
            out.push_back(0xFFFD);
            ++i;
            continue;
        }
        bool valid = i + extra < text.size();
        for (int k = 1; valid && k <= extra; ++k) {
            const auto byte = static_cast<uint8_t>(text[i + k]);
            valid = (byte & 0xC0) == 0x80;
            c = c << 6 | (byte & 0x3F);
        }
        valid = valid && c >= smallest && c < 0x110000 && !(c >= 0xD800 && c < 0xE000);
        out.push_back(valid ? c : 0xFFFD);
        i += valid ? extra + 1 : 1;
    }
    return out;
}

void append_utf8(uint32_t c, std::string& out) {
    const auto push = [&out](uint32_t byte) { out.push_back(static_cast<char>(byte)); };
    if (c < 0x80) {
        push(c);
    } else if (c < 0x800) {
        push(0xC0 | c >> 6);
        push(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        push(0xE0 | c >> 12);
        push(0x80 | (c >> 6 & 0x3F));
        push(0x80 | (c & 0x3F));
    } else {
        push(0xF0 | c >> 18);
        push(0x80 | (c >> 12 & 0x3F));
        push(0x80 | (c >> 6 & 0x3F));
        push(0x80 | (c & 0x3F));
    }
}

bool is_letter(uint32_t c) { return find_range(kLetters, c) != nullptr; }
bool is_number(uint32_t c) { return find_range(kNumbers, c) != nullptr; }
bool is_space(uint32_t c) { return find_range(kSpaces, c) != nullptr; }

std::vector<uint32_t> nfc(const std::vector<uint32_t>& text) {
    // Latin-1 text without combining marks is already in NFC; this is the common case.
    if (std::all_of(text.begin(), text.end(), [](uint32_t c) { return c < 0x300; })) return text;

    std::vector<uint32_t> d;
    d.reserve(text.size());
    for (const uint32_t c : text) decompose(c, d);

    // Canonical ordering: stable-sort each run of combining marks by combining class.
    for (size_t i = 0; i < d.size();) {
        if (combining_class(d[i]) == 0) {
            ++i;
            continue;
        }
        size_t end = i;
        while (end < d.size() && combining_class(d[end]) != 0) ++end;
        std::stable_sort(d.begin() + i, d.begin() + end, [](uint32_t a, uint32_t b) {
            return combining_class(a) < combining_class(b);
        });
        i = end;
    }

    // Composition: merge each character into the last starter unless something between blocks it.
    std::vector<uint32_t> out;
    out.reserve(d.size());
    size_t starter = SIZE_MAX;
    int last_class = -1;  // class of the last character kept after the starter, -1 if none
    for (const uint32_t c : d) {
        const int cls = combining_class(c);
        if (starter != SIZE_MAX && last_class < cls) {
            if (const uint32_t composed = compose(out[starter], c)) {
                out[starter] = composed;
                continue;
            }
        }
        if (cls == 0) {
            starter = out.size();
            last_class = -1;
        } else {
            last_class = cls;
        }
        out.push_back(c);
    }
    return out;
}

size_t complete_utf8_prefix(std::string_view bytes) {
    // Look back over at most three continuation bytes for the lead byte of the last character.
    for (size_t back = 1; back <= 4 && back <= bytes.size(); ++back) {
        const auto b = static_cast<uint8_t>(bytes[bytes.size() - back]);
        if ((b & 0xC0) == 0x80) continue;
        const size_t length = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1;
        return length > back ? bytes.size() - back : bytes.size();
    }
    return bytes.size();
}

}  // namespace tinyinfer::unicode
