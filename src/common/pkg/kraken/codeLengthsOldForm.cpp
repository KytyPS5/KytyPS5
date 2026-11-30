// Original work for KytyPS5 (independent Kraken research track).
// No code from ooz, SharpEmu, pkg-to-anyps5, PS5PCEM, LibProsperoPKG or any
// GPL-3.0 licensed source was read, copied, ported or adapted.
//
// Everything below is computed from the bitstream.  The only constants are
// structural facts recovered from the project's black-box trace: the initial
// adaptive state (32), its update, and the zig-zag/clamp shape of the code
// length value.  There is no per-symbol table and no oracle value in this file.

#include "common/pkg/kraken/codeLengthsOldForm.h"

#include "common/pkg/packageError.h"

#include <algorithm>
#include <string>

namespace Common::Pkg::Kraken {

namespace {

constexpr size_t kSymbolCount = 256;
constexpr int kMaxCodeLength = 11;
constexpr unsigned kMaxFieldBits = 32; // widest variable field we will read

[[noreturn]] void Corrupt(const std::string& message) {
    PkgFail(PkgError::Corrupt, message);
}

[[noreturn]] void Unsupported(const std::string& message) {
    PkgFail(PkgError::UnsupportedCompression, message);
}

std::string HexByte(size_t value) {
    constexpr char kDigits[] = "0123456789abcdef";
    std::string out = "0x";
    out.push_back(kDigits[(value >> 4) & 0x0Fu]);
    out.push_back(kDigits[value & 0x0Fu]);
    return out;
}

// MSB-first cursor over the caller's span.  The observed old-rle fields are
// consumed most-significant-bit first inside each byte (this was checked
// against every CLSYM line of the field trace); this cursor is intentionally
// local to this module and independent of the LSB-first ForwardBitReader.
class OldFormCursor {
public:
    OldFormCursor(std::span<const uint8_t> data, size_t startBit)
        : m_data(data), m_pos(startBit) {
        if (startBit > TotalBits()) {
            Corrupt("old-form code-length section starts past end at " +
                    FormatOldFormBitPosition(startBit));
        }
    }

    [[nodiscard]] size_t Position() const noexcept { return m_pos; }

    [[nodiscard]] size_t Remaining() const noexcept {
        return TotalBits() - m_pos;
    }

    // Number of consecutive zero bits at the cursor, without consuming them.
    // Capped so the derived variable-width field stays inside kMaxFieldBits.
    [[nodiscard]] size_t CountLeadingZeros() const noexcept {
        size_t count = 0;
        while (count < m_data.size() * 8 - m_pos) {
            const size_t at = m_pos + count;
            const unsigned bit = (m_data[at >> 3] >> (7 - (at & 7))) & 1u;
            if (bit != 0) {
                break;
            }
            ++count;
        }
        return count;
    }

    uint32_t Read(size_t width) {
        if (width == 0 || width > kMaxFieldBits) {
            Unsupported("old-form field width " + std::to_string(width) +
                        " at " + FormatOldFormBitPosition(m_pos));
        }
        if (width > Remaining()) {
            Corrupt("old-form code-length table truncated at " +
                    FormatOldFormBitPosition(m_pos));
        }
        uint32_t value = 0;
        for (size_t i = 0; i < width; ++i) {
            const size_t at = m_pos + i;
            const unsigned bit = (m_data[at >> 3] >> (7 - (at & 7))) & 1u;
            value = (value << 1) | bit;
        }
        m_pos += width;
        return value;
    }

    // The section's small variable-length integer: 2*(number of leading zeros
    // + 1) bits are read MSB-first, then one is subtracted.  Observed on every
    // skip-count and run-count header in the trace.
    uint32_t ReadVariable() {
        const size_t lz = CountLeadingZeros();
        const size_t width = 2 * (lz + 1);
        if (width > kMaxFieldBits) {
            Unsupported("old-form variable field width " +
                        std::to_string(width) + " at " +
                        FormatOldFormBitPosition(m_pos));
        }
        const uint32_t value = Read(width);
        return value - 1u;
    }

private:
    [[nodiscard]] size_t TotalBits() const noexcept {
        return m_data.size() * 8;
    }

    std::span<const uint8_t> m_data;
    size_t m_pos;
};

// Zig-zag map recovered from the trace: 0->0, 1->-1, 2->+1, 3->-2, ...
int ZigZag(uint32_t value) noexcept {
    if ((value & 1u) != 0u) {
        return -static_cast<int>((value + 1u) >> 1);
    }
    return static_cast<int>(value >> 1);
}

} // namespace

std::string FormatOldFormBitPosition(size_t absoluteBit) {
    const size_t byte = absoluteBit / 8;
    return "byte " + std::to_string(byte) + " (" + HexByte(byte) + "), bit " +
           std::to_string(absoluteBit % 8) + ", absolute bit " +
           std::to_string(absoluteBit);
}

std::string OldFormCodeLengthResult::Describe() const {
    return std::to_string(entries.size()) + " code-length pairs; start " +
           FormatOldFormBitPosition(startBit) + "; end " +
           FormatOldFormBitPosition(endBit) + "; forced=" +
           std::to_string(forced) + "; skipFlag=" + std::to_string(skipFlag);
}

OldFormCodeLengthResult ParseCodeLengthsOldForm(std::span<const uint8_t> data,
                                                size_t startBit) {
    OldFormCodeLengthResult result;
    result.startBit = startBit;
    result.endBit = startBit;

    OldFormCursor bits(data, startBit);

    const uint32_t variant = bits.Read(1);
    if (variant != 0u) {
        Unsupported("old-form code-length parser requires the old variant "
                    "(bit was " + std::to_string(variant) + ") at " +
                    FormatOldFormBitPosition(bits.Position() - 1));
    }

    const uint32_t subSelector = bits.Read(1);
    if (subSelector == 0u) {
        // Compact counted-pair table: a symbol count, then (symbol, length)
        // pairs where the length width is declared once.
        const uint32_t count = bits.Read(8);
        if (count == 0u) {
            Corrupt("old-form compact table has no symbols at " +
                    FormatOldFormBitPosition(bits.Position()));
        }
        if (count == 1u) {
            const uint32_t symbol = bits.Read(8);
            result.entries.push_back(
                OldFormCodeLengthEntry {static_cast<size_t>(symbol), 1});
            result.endBit = bits.Position();
            return result;
        }
        const uint32_t width = bits.Read(3);
        if (width > 4u) {
            Corrupt("old-form compact length width " + std::to_string(width) +
                    " is implausible at " + FormatOldFormBitPosition(bits.Position()));
        }
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t symbol = bits.Read(8);
            // A declared width of zero is a valid compact table: every symbol
            // has length 1, so no per-symbol length field is present.
            const uint32_t value = width == 0u ? 0u : bits.Read(width);
            const uint32_t length = value + 1u;
            if (length < 1u || length > kMaxCodeLength) {
                Corrupt("old-form compact code length out of range at " +
                        FormatOldFormBitPosition(bits.Position()));
            }
            result.entries.push_back(OldFormCodeLengthEntry {
                static_cast<size_t>(symbol), static_cast<uint8_t>(length)});
        }
        result.endBit = bits.Position();
        return result;
    }

    result.forced = bits.Read(2);
    result.skipFlag = bits.Read(1) != 0u;
    // Factual semantics (recovered from black-box reference behaviour): the
    // skip bit suppresses the *first* skip-count read only.  Every later
    // iteration still reads a skip count.  A skip flag of 0 reads it as usual.
    bool skipNextCount = result.skipFlag;

    size_t symbol = 0;
    int avg = 32;
    while (true) {
        const size_t skipPos = bits.Position();
        if (!skipNextCount) {
            const uint32_t skip = bits.ReadVariable();
            symbol += skip;
            if (symbol >= kSymbolCount) {
                break; // final skip terminates the section
            }
        }
        skipNextCount = false;

        const uint32_t run = bits.ReadVariable();
        if (run > kSymbolCount - symbol) {
            Corrupt("old-form run of " + std::to_string(run) +
                    " code lengths overruns symbol 256 at " +
                    FormatOldFormBitPosition(skipPos));
        }

        for (uint32_t i = 0; i < run; ++i) {
            const size_t lz = bits.CountLeadingZeros();
            const size_t width = lz + result.forced + 1;
            if (width > kMaxFieldBits) {
                Unsupported("old-form code-length field width " +
                            std::to_string(width) + " at " +
                            FormatOldFormBitPosition(bits.Position()));
            }
            const uint32_t v = bits.Read(width);
            // lz may be zero, so compute the offset with a signed multiply
            // instead of shifting a negative value (which is undefined).
            const int64_t vv = static_cast<int64_t>(v) +
                               (static_cast<int64_t>(lz) - 1) *
                                   (int64_t {1} << result.forced);
            const int adjusted = ZigZag(static_cast<uint32_t>(vv));
            const int base = (avg + 2) >> 2;
            const int codeLen = std::clamp(base + adjusted, 1, kMaxCodeLength);

            result.entries.push_back(
                OldFormCodeLengthEntry {symbol, static_cast<uint8_t>(codeLen)});

            avg = codeLen + ((3 * avg + 2) >> 2);
            ++symbol;
        }
        // Factual termination: the section ends as soon as the 256 symbol
        // positions are consumed.  Reading another skip count here would
        // overshoot the section (observed: 12 extra bits on a real tail
        // chunk where the final run lands exactly on symbol 256).
        if (symbol == kSymbolCount) {
            break;
        }
    }

    result.endBit = bits.Position();
    return result;
}

std::vector<uint8_t> ParseOldFormCodeLengthTable(std::span<const uint8_t> data,
                                                 size_t startBit) {
    const OldFormCodeLengthResult result =
        ParseCodeLengthsOldForm(data, startBit);
    std::vector<uint8_t> table(kSymbolCount, 0);
    for (const OldFormCodeLengthEntry& entry : result.entries) {
        if (entry.symbol >= kSymbolCount) {
            Corrupt("old-form code-length symbol >= 256 at " +
                    FormatOldFormBitPosition(result.endBit));
        }
        table[entry.symbol] = entry.length;
    }
    return table;
}

std::vector<uint8_t> ParseOldFormCodeLengthValues(std::span<const uint8_t> data,
                                                  size_t startBit) {
    const OldFormCodeLengthResult result =
        ParseCodeLengthsOldForm(data, startBit);
    std::vector<uint8_t> values;
    values.reserve(result.entries.size());
    for (const OldFormCodeLengthEntry& entry : result.entries) {
        values.push_back(entry.length);
    }
    return values;
}

} // namespace Common::Pkg::Kraken
