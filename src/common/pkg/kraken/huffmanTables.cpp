// Original work for KytyPS5 (independent Kraken research track, phase 2).
// SPDX-License-Identifier: GPL-2.0-only
// Designed from docs/pkg-kraken-format.md plus original design decisions.
// No code from ooz, SharpEmu, pkg-to-anyps5, PS5PCEM or LibProsperoPKG was
// read, copied, ported or adapted.

#include "common/pkg/kraken/huffmanTables.h"

#include "common/pkg/packageError.h"

namespace Common::Pkg::Kraken {

namespace {

// Old run-length code-length alphabet (original design, consistent with the
// 11-bit code-length limit stated in the format notes). Symbols are 4 bits:
//   0..11  literal code length (0 = unused, 1..11 = code length in bits)
//   12     repeat the previous non-zero length 3..6 times (2 extra bits)
//   13     repeat zero 3..6 times (2 extra bits)
//   14     repeat zero 7..22 times (4 extra bits)
//   15     end of table; remaining entries are unused
constexpr uint8_t kLiteralMax = 11;
constexpr uint8_t kRepeatPrevious = 12;
constexpr uint8_t kZeroShort = 13;
constexpr uint8_t kZeroMedium = 14;
constexpr uint8_t kTableEnd = 15;

[[noreturn]] void Corrupt(const char* message) {
    PkgFail(PkgError::Corrupt, message);
}

} // namespace

bool ReadCodeLengthForm(ForwardBitReader& bits, CodeLengthForm& form) {
    uint32_t bit = 0;
    if (!bits.Take(1, bit)) {
        return false;
    }
    form = (bit & 1u) ? CodeLengthForm::NewGolomb : CodeLengthForm::OldRunLength;
    return true;
}

void ParseCodeLengths(ForwardBitReader& bits, CodeLengthForm form,
                      size_t count, std::vector<uint8_t>& out) {
    if (form == CodeLengthForm::NewGolomb) {
        PkgFail(PkgError::UnsupportedCompression,
                "new Golomb-Rice code-length tables are not implemented");
    }

    out.assign(count, 0);
    size_t pos = 0;
    uint8_t last = 0;
    while (pos < count) {
        uint32_t symbol = 0;
        if (!bits.Take(4, symbol)) {
            Corrupt("code-length table truncated");
        }
        if (symbol <= kLiteralMax) {
            const auto length = static_cast<uint8_t>(symbol);
            out[pos++] = length;
            if (length != 0) {
                last = length;
            }
            continue;
        }
        if (symbol == kRepeatPrevious) {
            uint32_t extra = 0;
            if (!bits.Take(2, extra)) {
                Corrupt("code-length repeat run truncated");
            }
            const size_t run = 3 + extra;
            if (last == 0 || run > count - pos) {
                Corrupt("code-length repeat run overruns table");
            }
            for (size_t i = 0; i < run; ++i) {
                out[pos++] = last;
            }
            continue;
        }
        if (symbol == kZeroShort || symbol == kZeroMedium) {
            const size_t extraBits = (symbol == kZeroShort) ? 2 : 4;
            const size_t base = (symbol == kZeroShort) ? 3 : 7;
            uint32_t extra = 0;
            if (!bits.Take(extraBits, extra)) {
                Corrupt("code-length zero run truncated");
            }
            const size_t run = base + extra;
            if (run > count - pos) {
                Corrupt("code-length zero run overruns table");
            }
            for (size_t i = 0; i < run; ++i) {
                out[pos++] = 0;
            }
            continue;
        }
        // kTableEnd: remaining entries stay at their zero-initialized value.
        break;
    }
}

bool BuildCanonicalLUT(std::span<const uint8_t> codeLengths, CanonicalLUT& out) {
    constexpr size_t kMax = CanonicalLUT::MaxBits;
    size_t count[kMax + 1] = {};
    for (uint8_t length : codeLengths) {
        if (length > kMax) {
            return false;
        }
        if (length != 0) {
            count[length] += 1;
        }
    }

    uint32_t next[kMax + 1] = {};
    uint32_t code = 0;
    size_t used = 0;
    for (size_t length = 1; length <= kMax; ++length) {
        code = (code + static_cast<uint32_t>(count[length - 1])) << 1;
        next[length] = code;
        used += count[length];
        if (code + static_cast<uint32_t>(count[length]) > (uint32_t {1} << length)) {
            return false; // over-subscribed code space
        }
    }
    if (used == 0) {
        return false;
    }

    out.table.assign(size_t {1} << kMax, CanonicalLUT::Entry {});
    for (size_t symbol = 0; symbol < codeLengths.size(); ++symbol) {
        const size_t length = codeLengths[symbol];
        if (length == 0) {
            continue;
        }
        const uint32_t assigned = next[length]++;
        // The stream is LSB-first: the next bit to consume sits at bit 0 of
        // Peek(). A canonical code's first bit is its MSB, so reverse the
        // assigned code into the low `length` bits of the table index. Higher
        // index bits are then free, preserving prefix-freeness across lengths.
        uint32_t reversed = 0;
        for (size_t bit = 0; bit < length; ++bit) {
            if ((assigned >> bit) & 1u) {
                reversed |= uint32_t {1} << (length - 1 - bit);
            }
        }
        const size_t span = size_t {1} << (kMax - length);
        for (size_t i = 0; i < span; ++i) {
            CanonicalLUT::Entry& entry = out.table[(i << length) | reversed];
            entry.symbol = static_cast<uint32_t>(symbol);
            entry.length = static_cast<uint8_t>(length);
        }
    }
    return true;
}

bool DecodeSymbol(const CanonicalLUT& lut, ForwardBitReader& bits, uint32_t& symbol) {
    if (lut.table.empty() || !bits.Refill()) {
        return false;
    }
    // Peek returns the low MaxBits bits of the buffered window, zero-padded
    // near EOF. The matched entry's length says how many bits are real; a
    // longer code than the stream can supply fails in Ensure() below.
    const uint32_t prefix = bits.Peek(CanonicalLUT::MaxBits);
    const CanonicalLUT::Entry& entry = lut.table[prefix];
    if (entry.length == 0 || entry.length > CanonicalLUT::MaxBits) {
        return false;
    }
    if (!bits.Ensure(entry.length)) {
        return false;
    }
    bits.Consume(entry.length);
    symbol = entry.symbol;
    return true;
}

} // namespace Common::Pkg::Kraken
