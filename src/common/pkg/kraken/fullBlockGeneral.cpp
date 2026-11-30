// Original work for KytyPS5 (independent Kraken research track).
// See fullBlockGeneral.h for provenance and scope.  Every decoded value below
// comes from the bitstream.  Comparison numbers arrive through GeneralOracle
// and are only ever compared against, never used as decode inputs.

#include "common/pkg/kraken/fullBlockGeneral.h"

#include "common/pkg/kraken/chunkFrame.h"
#include "common/pkg/kraken/codeLengthsOldForm.h"
#include "common/pkg/kraken/huffmanTables.h"
#include "common/pkg/kraken/storedArraysDecode.h"

#include <algorithm>
#include <string>
#include <utility>

namespace Common::Pkg::Kraken {

namespace {

constexpr size_t kArrayStart = kChunkFrameSeedSize + 1; // seed + control byte
constexpr size_t kLitHeaderSize = 5;
constexpr uint8_t kLitEntropyType = 2;
constexpr size_t kMidpointBytes = 2;
constexpr uint32_t kMaxOutput = kChunkFrameMaxOutput;

GeneralFullResult Pending(const char* stage, size_t bit, std::string detail) {
    GeneralFullResult r;
    r.status = GeneralFullResult::Status::Pending;
    r.stage = stage;
    r.bitPos = bit;
    r.detail = std::move(detail);
    return r;
}

uint32_t ReadLe16(std::span<const uint8_t> data, size_t at) {
    return static_cast<uint32_t>(data[at]) |
           (static_cast<uint32_t>(data[at + 1]) << 8u);
}

// ---------------------------------------------------------------------------
// Lit frontiers.  Bit convention (same as the project's canonical LUT):
// a forward cursor reads stream bit (cursor + j) from bit j
// of the containing byte (LSB-first); a backward cursor reads stream bit
// (cursor - j) from bit 7-j (MSB-first).  In both cases consumed bit j is
// placed at index bit j of the 11-bit LUT key, because BuildCanonicalLUT
// reverses the canonical code into the low bits of its index.  The first
// symbol of a backward frontier is written to the highest index of its slice.
// ---------------------------------------------------------------------------
class LitCursor {
public:
    LitCursor(std::span<const uint8_t> bytes, size_t start, bool descending)
        : m_bytes(bytes), m_cursor(start), m_descending(descending) {}

    [[nodiscard]] size_t Cursor() const noexcept { return m_cursor; }
    [[nodiscard]] size_t Capacity() const noexcept { return m_bytes.size() * 8u; }

    bool Read(const CanonicalLUT& lut, uint8_t& symbol, uint8_t& width) const {
        uint32_t key = 0;
        for (size_t j = 0; j < CanonicalLUT::MaxBits; ++j) {
            size_t at = 0;
            if (m_descending) {
                if (j > m_cursor) {
                    return false; // would walk before bit zero
                }
                at = m_cursor - j;
            } else {
                at = m_cursor + j;
            }
            if (at >= Capacity()) {
                return false; // truncated code
            }
            const unsigned bit = m_descending
                ? static_cast<unsigned>((m_bytes[at >> 3] >> (7u - (at & 7u))) & 1u)
                : static_cast<unsigned>((m_bytes[at >> 3] >> (at & 7u)) & 1u);
            key |= bit << j;
        }
        const CanonicalLUT::Entry& cell = lut.table[key];
        if (cell.length == 0 || cell.length > CanonicalLUT::MaxBits) {
            return false;
        }
        symbol = static_cast<uint8_t>(cell.symbol);
        width = cell.length;
        return true;
    }

    bool Advance(uint8_t width) {
        if (m_descending) {
            if (width > m_cursor) {
                return false;
            }
            m_cursor -= width;
        } else {
            if (width > Capacity() - m_cursor) {
                return false;
            }
            m_cursor += width;
        }
        return true;
    }

private:
    std::span<const uint8_t> m_bytes;
    size_t m_cursor;
    bool m_descending;
};

bool Walk(const LitCursor& cursor, size_t count, const CanonicalLUT& lut,
          std::vector<uint8_t>& symbols, size_t& endBit) {
    symbols.clear();
    symbols.reserve(count);
    LitCursor next = cursor; // value copy: each frontier owns its position
    for (size_t i = 0; i < count; ++i) {
        uint8_t symbol = 0;
        uint8_t width = 0;
        if (!next.Read(lut, symbol, width) || !next.Advance(width)) {
            return false;
        }
        symbols.push_back(symbol);
    }
    endBit = next.Cursor();
    return true;
}

// ---------------------------------------------------------------------------
// Trailing packed-distance reader.  Each side keeps a 32-bit sliding window
// with the next bit at bit 31, refilled eight bits at a time from its own end
// of the trailing span.  The in-band value supplies the low nibble; the high
// nibble says how many leading window bits join it.  Rotating in a sentinel
// one keeps the last bit of the window available while shifting `take` bits.
// A value >= 0xf0 is the long form and is deliberately out of scope.
// ---------------------------------------------------------------------------
class TrailingDistanceReader {
public:
    TrailingDistanceReader(std::span<const uint8_t> bytes, size_t from,
                           size_t bound, bool fromFront)
        : m_bytes(bytes), m_pos(from), m_bound(bound), m_fromFront(fromFront) {
        Refill();
    }

    bool Read(uint8_t value, int32_t& distance) {
        if (value >= 0xf0u) {
            return false;
        }
        const unsigned take = static_cast<unsigned>(value >> 4u) + 4u;
        if (take >= 32u) {
            return false;
        }
        const uint32_t turned = Rotate(m_window | 1u, take);
        m_free += static_cast<int>(take);
        const uint32_t mask = (uint32_t {2} << take) - 1u;
        m_window = turned & ~mask;
        const uint32_t raw =
            ((turned & mask) << 4u) + (value & 0x0fu) - 248u;
        Refill();
        distance = -static_cast<int32_t>(raw);
        return true;
    }

private:
    static uint32_t Rotate(uint32_t value, unsigned n) noexcept {
        return n == 0 ? value : ((value << n) | (value >> (32u - n)));
    }

    uint8_t Pull() {
        uint8_t byte = 0;
        if (m_fromFront) {
            if (m_pos < m_bound && m_pos < m_bytes.size()) {
                byte = m_bytes[m_pos];
            }
            ++m_pos;
        } else {
            if (m_pos > 0) {
                --m_pos;
            }
            if (m_pos >= m_bound && m_pos < m_bytes.size()) {
                byte = m_bytes[m_pos];
            }
        }
        return byte;
    }

    void Refill() {
        while (m_free > 0) {
            const uint8_t byte = Pull();
            m_window |= static_cast<uint32_t>(byte) << m_free;
            m_free -= 8;
        }
    }

    std::span<const uint8_t> m_bytes;
    size_t m_pos;
    size_t m_bound;
    bool m_fromFront;
    uint32_t m_window = 0;
    int m_free = 24;
};

// ---------------------------------------------------------------------------
// MSB-first 32-bit window cursor used only for the u32 length-escape stream.
// Bit order and refill semantics are the ones observed in the reference
// behaviour: bytes enter the window most-significant first; a backward cursor
// walks bytes from the high end down.  ReadLength skips up to 12 leading zero
// bits, then reads (zeros + 7) bits and subtracts 64.
// ---------------------------------------------------------------------------
class MsbLengthCursor {
public:
    MsbLengthCursor(std::span<const uint8_t> bytes, bool forward)
        : m_bytes(bytes), m_forward(forward) {
        m_p = forward ? 0 : bytes.size();
        Refill();
    }

    bool ReadLength(uint32_t& value) {
        uint32_t zeros = 0;
        while (zeros < 32u && ((m_bits >> (31u - zeros)) & 1u) == 0u) {
            ++zeros;
        }
        if (zeros > 12u) {
            return false;
        }
        Take(zeros);
        Refill();
        const uint32_t width = zeros + 7u;
        if (width > 24u) {
            return false;
        }
        const uint32_t raw = Take(width);
        Refill();
        value = raw - 64u;
        return true;
    }

private:
    void Refill() {
        while (m_bit_pos > 0) {
            uint32_t byte = 0;
            if (m_forward) {
                if (m_p < m_bytes.size()) {
                    byte = m_bytes[m_p];
                }
                ++m_p;
            } else {
                if (m_p > 0) {
                    --m_p;
                }
                if (m_p < m_bytes.size()) {
                    byte = m_bytes[m_p];
                }
            }
            m_bits |= byte << static_cast<unsigned>(m_bit_pos);
            m_bit_pos -= 8;
        }
    }

    uint32_t Take(unsigned width) {
        if (width == 0) {
            return 0;
        }
        const uint32_t value = m_bits >> (32u - width);
        m_bits <<= width;
        m_bit_pos += static_cast<int>(width);
        return value;
    }

    std::span<const uint8_t> m_bytes;
    bool m_forward;
    size_t m_p = 0;
    uint32_t m_bits = 0;
    int m_bit_pos = 24;
};

// ---------------------------------------------------------------------------
// My own recent-offset window.  Four slots, most-recent first:
//   slot[0] = distance used by the most recent command,
//   slot[1]/slot[2] = progressively older distances,
//   slot[3] = pending fresh distance read from the trailing region.
// A command's two-bit selector picks slot[selector].  The chosen slot moves
// to the front; a fresh selection (3) also advances the trailing cursor, so
// the next command preloads the following fresh distance into slot[3].
// Initial slots (-8,-8,-8,0) are the format's eight-byte recent baseline.
// Distances are negative byte displacements from the output cursor.
// ---------------------------------------------------------------------------
class RecentOffsetWindow {
public:
    RecentOffsetWindow() : m_slot {-8, -8, -8, 0} {}

    int32_t Use(size_t selector, int32_t fresh, size_t& freshCursor) {
        m_slot[3] = fresh;
        const int32_t chosen = m_slot[selector];
        if (selector == 3) {
            m_slot[3] = m_slot[2];
            m_slot[2] = m_slot[1];
            m_slot[1] = m_slot[0];
            m_slot[0] = chosen;
            ++freshCursor;
        } else if (selector == 2) {
            m_slot[2] = m_slot[1];
            m_slot[1] = m_slot[0];
            m_slot[0] = chosen;
        } else if (selector == 1) {
            m_slot[1] = m_slot[0];
            m_slot[0] = chosen;
        }
        return chosen;
    }

private:
    int32_t m_slot[4];
};

// ---------------------------------------------------------------------------
// Excess-framing region.  A chunk whose control byte (bit 7 set) declares N
// trailing bytes keeps its packed distance/length escape bitstream in the
// LAST N bytes of the chunk; the entropy arrays end before them.  N == 0 is
// the no-excess framing used by the single-chunk target block.
// ---------------------------------------------------------------------------
struct ExcessRegion {
    bool flag = false;
    size_t count = 0;
    size_t arrayEnd = 0; // exclusive end of the entropy-array bytes
    size_t header = 0;   // first byte after the control [+ continuation] byte
};

// A chunk carries an 8-byte literal seed unless it continues a previous chunk's
// output window (restart bit clear), in which case its control byte is first.
constexpr size_t kArrayStartFor(bool withSeed) {
    return (withSeed ? kChunkFrameSeedSize : 0u) + 1u;
}

ExcessRegion ReadExcessRegion(std::span<const uint8_t> chunk, bool withSeed) {
    ExcessRegion region;
    region.arrayEnd = chunk.size();
    const size_t controlAt = withSeed ? kChunkFrameSeedSize : 0u;
    region.header = controlAt + 1u;
    if (chunk.size() < controlAt + 1u) {
        return region;
    }
    const uint8_t control = chunk[controlAt];
    if ((control & 0xC0u) != 0x80u) {
        return region;
    }
    size_t count = control & 0x3Fu;
    size_t extra = 0;
    if (count > 0x1Fu) {
        if (chunk.size() <= controlAt + 1u) {
            PkgFail(PkgError::Corrupt, "excess count continuation is truncated");
        }
        count += static_cast<size_t>(chunk[controlAt + 1u]) * 0x20u;
        extra = 1;
    }
    const size_t header = controlAt + 1u + extra;
    region.header = header;
    if (count > chunk.size() || header > chunk.size() - count) {
        PkgFail(PkgError::Corrupt, "excess region does not fit in the chunk");
    }
    region.flag = true;
    region.count = count;
    region.arrayEnd = chunk.size() - count;
    return region;
}

} // namespace

static std::string HexByte(uint8_t v) {
    constexpr char d[] = "0123456789abcdef";
    std::string s = "0x";
    s.push_back(d[(v >> 4) & 0xF]);
    s.push_back(d[v & 0xF]);
    return s;
}

// Decodes ONE entropy array starting at absolute byte `byteStart` and writes
// its symbols to `out`.  Stored arrays copy verbatim; long-form type-2 Huffman
// arrays parse their own code-length section, build a canonical LUT and walk
// three frontiers exactly like the verified Lit path.  `endByte` receives the
// exclusive end of the array (header + declared source bytes).
bool DecodeEntropyArrayAt(std::span<const uint8_t> payload, size_t byteStart,
                          std::vector<uint8_t>& out, size_t& endByte,
                          std::string& why) {
    if (byteStart + 1u > payload.size()) {
        why = "array header lies past the payload";
        return false;
    }
    const uint8_t first = payload[byteStart];
    const uint8_t type = static_cast<uint8_t>((first >> 4u) & 7u);
    if (type == 0u) {
        try {
            std::vector<uint8_t> bytes;
            const size_t consumed = DecodeStoredArrayDeclared(
                payload.subspan(byteStart), bytes);
            out = std::move(bytes);
            endByte = byteStart + consumed;
            return true;
        } catch (const PkgException& error) {
            why = error.what();
            return false;
        }
    }
    if (type != kLitEntropyType || (first & 0x80u) != 0) {
        why = "array " + HexByte(first) + " type=" + std::to_string(type) +
              ((first & 0x80u) ? " compact-header" : "") + " unsupported";
        return false;
    }
    const size_t header = byteStart + kLitHeaderSize;
    if (header > payload.size() || header < byteStart) {
        why = "Huffman array header is truncated";
        return false;
    }
    const uint32_t bits = (static_cast<uint32_t>(payload[byteStart + 1u]) << 24u) |
                          (static_cast<uint32_t>(payload[byteStart + 2u]) << 16u) |
                          (static_cast<uint32_t>(payload[byteStart + 3u]) << 8u) |
                          static_cast<uint32_t>(payload[byteStart + 4u]);
    const size_t srcSize = static_cast<size_t>(bits & 0x3ffffu);
    const size_t count =
        static_cast<size_t>(((bits >> 18u) | (static_cast<uint32_t>(first) << 14u)) &
                            0x3ffffu) + 1u;
    if (srcSize < 2u || header + srcSize > payload.size() || count == 0 ||
        count > kMaxOutput) {
        why = "Huffman array source/symbol sizes are inconsistent";
        return false;
    }
    OldFormCodeLengthResult section;
    try {
        section = ParseCodeLengthsOldForm(payload, header * 8u);
    } catch (const PkgException& error) {
        why = std::string("code-lengths: ") + error.what();
        return false;
    }
    std::vector<uint8_t> lengths(256, 0);
    for (const OldFormCodeLengthEntry& entry : section.entries) {
        if (entry.symbol >= lengths.size()) {
            why = "code-length symbol is outside the alphabet";
            return false;
        }
        lengths[entry.symbol] = entry.length;
    }
    // A table with a single used symbol repeats that byte for the whole array;
    // such arrays are short and carry no Huffman payload of their own.
    size_t usedSymbols = 0;
    size_t onlySymbol = 0;
    for (size_t i = 0; i < lengths.size(); ++i) {
        if (lengths[i] != 0) {
            ++usedSymbols;
            onlySymbol = i;
        }
    }
    if (usedSymbols == 1) {
        out.assign(count, static_cast<uint8_t>(onlySymbol));
        endByte = header + srcSize;
        return true;
    }
    CanonicalLUT lut;
    if (!BuildCanonicalLUT(lengths, lut)) {
        why = "parsed lengths do not form a canonical LUT";
        return false;
    }
    if (section.endBit < header * 8u) {
        why = "code-length section ends before the Huffman source";
        return false;
    }
    const size_t relEnd = section.endBit - header * 8u;
    const size_t midFieldByte = (relEnd + 7u) / 8u;
    const size_t midFieldPos = header + midFieldByte;
    const size_t frontBit = (midFieldByte + kMidpointBytes) * 8u;
    if (midFieldPos + kMidpointBytes > header + srcSize) {
        why = "midpoint field lies outside the Huffman source";
        return false;
    }
    const size_t midpoint = ReadLe16(payload, midFieldPos);
    const size_t midBit = frontBit + midpoint * 8u;
    const auto window = payload.subspan(header, srcSize);
    const size_t totalBits = window.size() * 8u;
    if (frontBit > totalBits || midBit > totalBits || totalBits == 0) {
        why = "frontier start lies outside the Huffman window";
        return false;
    }
    const size_t frontCount = (count + 2u) / 3u;
    const size_t backCount = (count + 1u) / 3u;
    const size_t midCount = count / 3u;
    std::vector<uint8_t> front, middle, back;
    size_t frontEnd = 0, midEnd = 0, backEnd = 0;
    if (!Walk(LitCursor(window, frontBit, false), frontCount, lut, front, frontEnd)) {
        why = "forward frontier cannot decode";
        return false;
    }
    if (!Walk(LitCursor(window, midBit, false), midCount, lut, middle, midEnd)) {
        why = "midpoint frontier cannot decode";
        return false;
    }
    if (!Walk(LitCursor(window, totalBits - 1u, true), backCount, lut, back, backEnd)) {
        why = "backward frontier cannot decode";
        return false;
    }
    out.assign(count, 0);
    for (size_t i = 0; i < count; ++i) {
        const size_t slot = i % 3u;
        const size_t ordinal = i / 3u;
        out[i] = slot == 0   ? front[ordinal]
                 : slot == 1 ? back[ordinal]
                             : middle[ordinal];
    }
    endByte = header + srcSize;
    return true;
}

namespace {

GeneralFullResult DecodeChunkCore(std::span<const uint8_t> payload,
                                  uint32_t uncomp, uint32_t evenComp,
                                  uint8_t flags, size_t codeLengthStartBit,
                                  size_t huffSrcEnd, size_t litCount,
                                  const GeneralOracle& oracle, bool withSeed,
                                  std::vector<uint8_t>* prefix,
                                  size_t* produced) {
    // ---- framing ----------------------------------------------------------
    if (payload.empty() || uncomp == 0 || uncomp > kMaxOutput) {
        return Pending("framing", 0, "invalid payload or uncompressed size");
    }
    // A chunk whose stored length equals its uncompressed length is a verbatim
    // copy (the format's incompressible fallback).  This is independent of the
    // newLZ flag and is checked before interpreting any entropy header.
    if (payload.size() == uncomp) {
        std::vector<uint8_t> written;
        if (prefix != nullptr) {
            written = *prefix;
        }
        written.insert(written.end(), payload.begin(), payload.end());
        GeneralFullResult stage;
        stage.output = std::move(written);
        stage.stage = "complete";
        stage.status = GeneralFullResult::Status::Ok;
        stage.bitPos = payload.size() * 8u;
        if (produced != nullptr) {
            *produced = payload.size();
        }
        return stage;
    }
    // A chunk whose newLZ bit is clear is a bare entropy-coded byte array: no
    // seed, no control byte, no match loop.  Its declared source must be
    // consumed exactly and produce the chunk's output size.
    if ((flags & 0x02u) == 0u) {
        std::vector<uint8_t> bare;
        size_t endByte = 0;
        std::string why;
        if (!DecodeEntropyArrayAt(payload, 0, bare, endByte, why)) {
            return Pending("arrays", 0, why);
        }
        if (endByte != payload.size() || bare.size() != uncomp) {
            return Pending("arrays", endByte * 8u,
                           "bare chunk did not consume its source or fill its output");
        }
        std::vector<uint8_t> written;
        if (prefix != nullptr) {
            written = *prefix;
        }
        written.insert(written.end(), bare.begin(), bare.end());
        GeneralFullResult stage;
        stage.output = std::move(written);
        stage.stage = "complete";
        stage.status = GeneralFullResult::Status::Ok;
        stage.bitPos = payload.size() * 8u;
        if (produced != nullptr) {
            *produced = bare.size();
        }
        return stage;
    }

    uint8_t seed[kChunkFrameSeedSize] = {};
    ExcessRegion excess;
    try {
        const ChunkGeometry geometry =
            ParseChunkGeometry(static_cast<uint32_t>(payload.size()), evenComp,
                               uncomp, flags);
        if (geometry.split) {
            return Pending("framing", 0, "expected single-chunk geometry");
        }
        if (payload.size() <= kChunkFrameSeedSize) {
            return Pending("framing", kChunkFrameSeedSize * 8,
                           "payload has no excess-control byte");
        }
        excess = ReadExcessRegion(payload, withSeed);
        if (withSeed) {
            CopySeed(payload, seed);
        }
        if (excess.arrayEnd <= excess.header + kLitHeaderSize) {
            return Pending("framing", kChunkFrameSeedSize * 8,
                           "excess region leaves no entropy arrays");
        }
    } catch (const PkgException& error) {
        return Pending("framing", 0, error.what());
    }
    (void)seed;

    // The dedicated code-length + Lit walk below is the single-Huffman-array
    // fast path.  Blocks whose Lit array is stored (type 0) are handled by the
    // generic per-array chain further down, so the fast path is skipped.
    const size_t arrayStart = excess.header;
    const bool litIsType2LongForm =
        arrayStart < payload.size() &&
        ((payload[arrayStart] >> 4u) & 7u) == kLitEntropyType &&
        (payload[arrayStart] & 0x80u) == 0;
    // Derive the Lit header from the actual array start (after the optional
    // excess-control continuation byte).  Caller-supplied fast-path values are
    // only advisory: the array start is determined solely by the payload.
    size_t litCodeLengthStartBit = codeLengthStartBit;
    size_t litHuffSrcEnd = huffSrcEnd;
    size_t litSymbolCount = litCount;
    if (litIsType2LongForm && arrayStart + kLitHeaderSize <= payload.size()) {
        const uint32_t bits =
            (static_cast<uint32_t>(payload[arrayStart + 1u]) << 24u) |
            (static_cast<uint32_t>(payload[arrayStart + 2u]) << 16u) |
            (static_cast<uint32_t>(payload[arrayStart + 3u]) << 8u) |
            static_cast<uint32_t>(payload[arrayStart + 4u]);
        const size_t srcSize = static_cast<size_t>(bits & 0x3ffffu);
        const size_t count =
            static_cast<size_t>(((bits >> 18u) |
                                 (static_cast<uint32_t>(payload[arrayStart]) << 14u)) &
                                0x3ffffu) + 1u;
        if (srcSize >= 2u && arrayStart + kLitHeaderSize + srcSize <= payload.size() &&
            count != 0 && count <= kMaxOutput) {
            litCodeLengthStartBit = (arrayStart + kLitHeaderSize) * 8u;
            litHuffSrcEnd = arrayStart + kLitHeaderSize + srcSize;
            litSymbolCount = count;
        }
    }
    GeneralFullResult stage;
    if (litIsType2LongForm) {
        // ---- stage 1: general code-length section -----------------------------
        OldFormCodeLengthResult section;
        try {
            section = ParseCodeLengthsOldForm(payload, litCodeLengthStartBit);
        } catch (const PkgException& error) {
            return Pending("code-lengths", litCodeLengthStartBit, error.what());
        }
        stage.codeLengthEndBit = section.endBit;
        stage.codeLengths.assign(256, 0);
        for (const OldFormCodeLengthEntry& entry : section.entries) {
            if (entry.symbol >= stage.codeLengths.size()) {
                return Pending("code-lengths", section.endBit,
                               "code-length symbol is outside the alphabet");
            }
            stage.codeLengths[entry.symbol] = entry.length;
        }
        if (!oracle.codeLengths256.empty()) {
            const auto& expected = oracle.codeLengths256;
            if (expected.size() != stage.codeLengths.size()) {
                return Pending("code-lengths", section.endBit,
                               "expected length table has the wrong size");
            }
            for (size_t i = 0; i < expected.size(); ++i) {
                if (stage.codeLengths[i] != expected[i]) {
                    GeneralFullResult r = Pending(
                        "code-lengths", section.endBit,
                        "parsed length differs from expected at symbol " +
                            std::to_string(i));
                    r.firstDiffIndex = i;
                    r.parsedValue = stage.codeLengths[i];
                    r.expectedValue = expected[i];
                    r.codeLengthEndBit = section.endBit;
                    return r;
                }
            }
        }

        // ---- Lit array framing ------------------------------------------------
        const size_t huffBegin = arrayStart + kLitHeaderSize;
        if (litHuffSrcEnd <= huffBegin || litHuffSrcEnd > payload.size() ||
            litSymbolCount == 0 || litSymbolCount > kMaxOutput) {
            return Pending("lit-framing", section.endBit,
                           "inconsistent Lit source range or symbol count");
        }
        const uint8_t litType =
            static_cast<uint8_t>((payload[arrayStart] >> 4u) & 7u);
        if (litType != kLitEntropyType || (payload[arrayStart] & 0x80u) != 0) {
            return Pending("lit-framing", arrayStart * 8,
                           "Lit is not a long-form type-2 Huffman array");
        }
        // The code-length section ends on a byte boundary; the two midpoint bytes
        // follow.  Their value offsets the middle frontier from the front one.
        if (section.endBit < huffBegin * 8u) {
            return Pending("lit-framing", section.endBit,
                           "code-length section ends before the Huffman source");
        }
        const size_t relEnd = section.endBit - huffBegin * 8u;
        const size_t midFieldByte = (relEnd + 7u) / 8u;
        const size_t midFieldPos = huffBegin + midFieldByte;
        const size_t frontBit = (midFieldByte + kMidpointBytes) * 8u;
        if (midFieldPos + kMidpointBytes > litHuffSrcEnd) {
            return Pending("lit-midpoint", static_cast<size_t>(midFieldPos) * 8,
                           "midpoint field lies outside the Huffman source");
        }
        const size_t midpoint = ReadLe16(payload, midFieldPos); // byte offset
        const size_t midBit = frontBit + midpoint * 8u;
        const auto window = payload.subspan(
            static_cast<std::ptrdiff_t>(huffBegin),
            static_cast<std::ptrdiff_t>(litHuffSrcEnd - huffBegin));
        const size_t totalBits = window.size() * 8u;
        if (frontBit > totalBits || midBit > totalBits || totalBits == 0) {
            return Pending("lit-midpoint", section.endBit,
                           "frontier start lies outside the Huffman window");
        }

        // ---- stage 2: LUT and three independently walked Lit frontiers --------
        CanonicalLUT lut;
        if (!BuildCanonicalLUT(stage.codeLengths, lut)) {
            return Pending("lit-lut", section.endBit,
                           "parsed lengths do not form a canonical LUT");
        }
        const size_t frontCount = (litSymbolCount + 2u) / 3u;
        const size_t backCount = (litSymbolCount + 1u) / 3u;
        const size_t midCount = litSymbolCount / 3u;

        std::vector<uint8_t> front, middle, back;
        size_t frontEnd = 0, midEnd = 0, backEnd = 0;
        if (!Walk(LitCursor(window, frontBit, false), frontCount, lut, front,
                  frontEnd)) {
            return Pending("lit-front", frontEnd,
                           "forward Lit frontier cannot decode");
        }
        if (!Walk(LitCursor(window, midBit, false), midCount, lut, middle,
                  midEnd)) {
            return Pending("lit-mid", midEnd,
                           "midpoint Lit frontier cannot decode");
        }
        if (!Walk(LitCursor(window, totalBits - 1u, true), backCount, lut, back,
                  backEnd)) {
            return Pending("lit-back", litHuffSrcEnd * 8u - backEnd,
                           "backward Lit frontier cannot decode");
        }
        if (frontEnd > midBit || midEnd > backEnd + 1u) {
            return Pending("lit-front", frontEnd, "Lit frontiers overlap");
        }
        stage.frontBits = frontEnd - frontBit;
        stage.midBits = midEnd - midBit;
        stage.backBits = (totalBits - 1u) - backEnd;
        stage.literals.assign(litSymbolCount, 0);
        for (size_t i = 0; i < litSymbolCount; ++i) {
            const size_t slot = i % 3u;
            const size_t ordinal = i / 3u;
            stage.literals[i] = slot == 0   ? front[ordinal]
                                : slot == 1 ? back[ordinal]
                                            : middle[ordinal];
        }
        stage.litCount = litCount;

        // ---- stage 3: stored Cmd / Offs / Len and trailing region -------------
    }
    // Decode the four entropy arrays (Lit, Cmd, Offs, Len) sequentially.  Each
    // array carries its own header, so stored and Huffman arrays mix freely and
    // no byte range is assumed.
    std::vector<uint8_t> litArray;
    StoredArraysResult arrays;
    size_t arrayCursor = arrayStart;
    std::string arrayWhy;
    {
        const size_t limit = excess.arrayEnd;
        if (limit > payload.size()) {
            return Pending("arrays", huffSrcEnd * 8u,
                           "excess boundary lies past the payload");
        }
        std::vector<uint8_t>* const targets[] = {&litArray, &arrays.cmd,
                                                 &arrays.offs, &arrays.len};
        for (std::vector<uint8_t>* target : targets) {
            size_t next = 0;
            if (!DecodeEntropyArrayAt(payload.first(limit), arrayCursor, *target,
                                      next, arrayWhy)) {
                return Pending("arrays", arrayCursor * 8u, arrayWhy);
            }
            if (next <= arrayCursor || next > limit) {
                return Pending("arrays", arrayCursor * 8u,
                               "array chain leaves the array region");
            }
            arrayCursor = next;
        }
        arrays.trailing = payload.subspan(arrayCursor,
                                          limit - arrayCursor);
    }
    stage.cmdCount = arrays.cmd.size();
    stage.offCount = arrays.offs.size();
    stage.lenCount = arrays.len.size();
    stage.literals = litArray;
    stage.litCount = litArray.size();

    // ---- stage 3: distance stream, u32 length escapes and expansion -------
    // Distances come from the trailing region between the last array and the
    // excess boundary; the 0xFF length escapes use the excess region when the
    // chunk declares one, otherwise the same trailing window.
    const std::span<const uint8_t> escapeBytes =
        excess.flag ? payload.subspan(excess.arrayEnd) : arrays.trailing;

    std::vector<uint32_t> packedLengths;
    packedLengths.reserve(arrays.len.size());
    size_t escapeCount = 0;
    for (uint8_t value : arrays.len) {
        if (value == 0xffu) {
            ++escapeCount;
        }
        packedLengths.push_back(static_cast<uint32_t>(value));
    }
    std::vector<uint32_t> escapes;
    if (escapeCount != 0) {
        if (escapeCount > 512u) {
            return Pending("trailing", arrayCursor * 8u,
                           "too many u32 length escapes");
        }
        MsbLengthCursor forwardEscapes(escapeBytes, true);
        MsbLengthCursor backwardEscapes(escapeBytes, false);
        escapes.assign(escapeCount, 0);
        size_t index = 0;
        while (index + 1u < escapeCount) {
            if (!forwardEscapes.ReadLength(escapes[index]) ||
                !backwardEscapes.ReadLength(escapes[index + 1u])) {
                return Pending("trailing", arrayCursor * 8u,
                               "u32 length escape could not be read");
            }
            index += 2u;
        }
        if (index < escapeCount && !forwardEscapes.ReadLength(escapes[index])) {
            return Pending("trailing", arrayCursor * 8u,
                           "u32 length escape could not be read");
        }
        size_t used = 0;
        for (uint32_t& value : packedLengths) {
            if (value == 0xffu) {
                if (used >= escapes.size()) {
                    return Pending("trailing", arrayCursor * 8u,
                                   "length escape count mismatch");
                }
                value = escapes[used++] + 0xffu;
            }
        }
    }
    std::vector<uint32_t> lens;
    lens.reserve(packedLengths.size());
    for (uint32_t value : packedLengths) {
        lens.push_back(value + 3u);
    }
    stage.lengths = lens;

    TrailingDistanceReader fromFront(arrays.trailing, 0,
                                     arrays.trailing.size(), true);
    TrailingDistanceReader fromBack(arrays.trailing, arrays.trailing.size(),
                                    0, false);
    std::vector<int32_t> offsets;
    offsets.reserve(arrays.offs.size());
    for (size_t i = 0; i < arrays.offs.size(); ++i) {
        TrailingDistanceReader& reader =
            (i % 2u == 0u) ? fromFront : fromBack;
        int32_t distance = 0;
        if (!reader.Read(arrays.offs[i], distance)) {
            return Pending("trailing", arrayCursor * 8u,
                           "long-form packed distance is out of scope");
        }
        offsets.push_back(distance);
    }
    stage.offsets = offsets;

    // ---- stage 4: match loop (chunk literal model from the flags) ---------
    // Literal model bit 0x01 selects the delta ("type 0") model when set and
    // the raw ("type 1") model when clear, exactly as the verified target and
    // tail chunks behave.
    const bool deltaLiterals = (flags & 0x01u) != 0u;

    std::vector<uint8_t> written;
    written.reserve(uncomp);
    if (prefix != nullptr) {
        written = *prefix;
    }
    if (withSeed) {
        written.insert(written.end(), payload.begin(),
                       payload.begin() + static_cast<std::ptrdiff_t>(kChunkFrameSeedSize));
    }
    const size_t chunkBase = (prefix != nullptr) ? prefix->size() : 0u;


    int32_t recent[7] = {0, 0, 0, -8, -8, -8, 0};
    int32_t lastOffset = -8;
    size_t literalCursor = 0;
    size_t lengthCursor = 0;
    size_t offsetCursor = 0;

    const auto deltaApply = [&](size_t at, size_t length) {
        for (size_t c = 0; c < length; ++c) {
            const int64_t back = static_cast<int64_t>(at) + static_cast<int64_t>(c) +
                                 lastOffset;
            const uint8_t prev =
                (back >= 0 && static_cast<size_t>(back) < written.size())
                    ? written[static_cast<size_t>(back)]
                    : 0;
            written[at + c] = static_cast<uint8_t>(stage.literals[literalCursor + c] + prev);
        }
        literalCursor += length;
    };

    for (uint8_t command : arrays.cmd) {
        size_t literalRun = static_cast<size_t>(command & 3u);
        const size_t selector = static_cast<size_t>(command >> 6u);
        const size_t matchField = static_cast<size_t>((command >> 2u) & 0x0fu);
        if (literalRun == 3u) {
            if (lengthCursor >= lens.size()) {
                return Pending("match", written.size() * 8,
                               "literal-run escape has no length value");
            }
            literalRun = lens[lengthCursor++];
        }
        if (selector > 3u) {
            return Pending("match", written.size() * 8,
                           "offset selector is out of range");
        }
        recent[6] = offsetCursor < offsets.size() ? offsets[offsetCursor] : 0;
        if (literalRun > stage.literals.size() - literalCursor ||
            literalRun > static_cast<size_t>(uncomp) - (written.size() - chunkBase)) {
            return Pending("match", written.size() * 8,
                           "literal run exceeds literals or output capacity");
        }
        if (literalRun != 0) {
            const size_t at = written.size();
            written.resize(at + literalRun);
            if (deltaLiterals) {
                deltaApply(at, literalRun);
            } else {
                for (size_t i = 0; i < literalRun; ++i) {
                    written[at + i] = stage.literals[literalCursor + i];
                }
                literalCursor += literalRun;
            }
        }

        const int32_t offset = recent[selector + 3];
        recent[selector + 3] = recent[selector + 2];
        recent[selector + 2] = recent[selector + 1];
        recent[selector + 1] = recent[selector];
        recent[3] = offset;
        lastOffset = offset;
        offsetCursor += ((selector + 1u) & 4u) >> 2u;

        size_t matchLength = 0;
        if (matchField != 15u) {
            matchLength = matchField + 2u;
        } else {
            if (lengthCursor >= lens.size()) {
                return Pending("match", written.size() * 8,
                               "match-length escape has no length value");
            }
            matchLength = static_cast<size_t>(14) + lens[lengthCursor++];
        }
        if (matchLength > static_cast<size_t>(uncomp) - (written.size() - chunkBase)) {
            return Pending("match", written.size() * 8,
                           "match length is outside the output");
        }
        const int64_t from = static_cast<int64_t>(written.size()) +
                             static_cast<int64_t>(offset);
        if (from < 0 || from >= static_cast<int64_t>(written.size())) {
            return Pending("match", written.size() * 8,
                           "match source is outside written output");
        }
        for (size_t i = 0; i < matchLength; ++i) {
            written.push_back(written[static_cast<size_t>(from) + i]);
        }
    }

    if (offsetCursor != offsets.size() || lengthCursor != lens.size()) {
        return Pending("match", written.size() * 8,
                       "offset or length stream was not fully consumed");
    }
    const size_t leftover = stage.literals.size() - literalCursor;
    if (leftover != static_cast<size_t>(uncomp) - (written.size() - chunkBase)) {
        return Pending("output-size", written.size() * 8,
                       "remaining literals do not fill the block exactly (written=" +
                           std::to_string(written.size()) + ", base=" +
                           std::to_string(chunkBase) + ", uncomp=" +
                           std::to_string(uncomp) + ", remainder=" +
                           std::to_string(leftover) + ")");
    }
    if (leftover != 0) {
        const size_t at = written.size();
        written.resize(at + leftover);
        if (deltaLiterals) {
            deltaApply(at, leftover);
        } else {
            for (size_t i = 0; i < leftover; ++i) {
                written[at + i] = stage.literals[literalCursor + i];
            }
            literalCursor += leftover;
        }
    }

    if (produced != nullptr) {
        *produced = written.size() - chunkBase;
    }
    stage.output = std::move(written);
    stage.stage = "complete";
    stage.status = GeneralFullResult::Status::Ok;
    stage.bitPos = static_cast<size_t>(payload.size()) * 8u;
    return stage;
}

} // namespace

// Decodes a whole block: one chunk, or two chunks that share one output window.
GeneralFullResult DecodeFullBlockGeneral(std::span<const uint8_t> payload,
                                         uint32_t uncomp, uint32_t evenComp,
                                         uint8_t flags,
                                         size_t codeLengthStartBit,
                                         size_t huffSrcEnd, size_t litCount,
                                         const GeneralOracle& oracle) {
    if (payload.empty() || uncomp == 0 || uncomp > kMaxOutput * 2u) {
        return Pending("framing", 0, "invalid payload or uncompressed size");
    }
    ChunkGeometry geometry;
    try {
        geometry = ParseChunkGeometry(static_cast<uint32_t>(payload.size()),
                                      evenComp, uncomp, flags);
    } catch (const PkgException& error) {
        return Pending("framing", 0, error.what());
    }
    if (!geometry.split) {
        size_t produced = 0;
        return DecodeChunkCore(payload, uncomp, evenComp, flags,
                               codeLengthStartBit, huffSrcEnd, litCount, oracle,
                               true, nullptr, &produced);
    }
    // Two chunks: the first carries the seed; the second continues the window
    // unless its restart bit is set, in which case it starts with its own seed.
    const size_t chunk0Comp = geometry.comp0;
    const size_t chunk0Dst = std::min<size_t>(uncomp, kChunkFrameMaxOutput);
    const size_t chunk1Dst = static_cast<size_t>(uncomp) - chunk0Dst;
    const uint8_t chunk0Flags = static_cast<uint8_t>(geometry.flags0);
    const uint8_t chunk1Flags = static_cast<uint8_t>(geometry.flags1);
    const bool restart1 = geometry.restart1;

    const std::span<const uint8_t> chunk0 = payload.first(chunk0Comp);
    const std::span<const uint8_t> chunk1 = payload.subspan(chunk0Comp);

    std::vector<uint8_t> combined;
    {
        GeneralFullResult first = DecodeChunkCore(
            chunk0, static_cast<uint32_t>(chunk0Dst), 0, chunk0Flags,
            codeLengthStartBit, huffSrcEnd, litCount, oracle, true, nullptr,
            nullptr);
        if (first.status != GeneralFullResult::Status::Ok) {
            return first;
        }
        combined = std::move(first.output);
    }
    {
        // An incompressible chunk is stored verbatim: its stored size equals its
        // output size and it has no seed, control byte or entropy arrays.  Check
        // this before any framing parse, whose bytes would otherwise be raw data.
        const bool secondStoredVerbatim = chunk1.size() == chunk1Dst;
        size_t litHeaderAt = 0;
        size_t secondClStart = 0;
        size_t secondHuffEnd = 0;
        size_t secondCount = 0;
        if (!secondStoredVerbatim) {
        ExcessRegion chunk1Excess;
        try {
            chunk1Excess = ReadExcessRegion(chunk1, restart1);
        } catch (const PkgException& error) {
            return Pending("framing", combined.size() * 8u, error.what());
        }
        litHeaderAt = chunk1Excess.header;
        if (chunk1.size() <= litHeaderAt + kLitHeaderSize) {
            return Pending("framing", combined.size() * 8u,
                           "second chunk is too short for an array header");
        }
        const uint8_t firstByte = chunk1[litHeaderAt];
        if ((firstByte & 0x80u) == 0 && ((firstByte >> 4u) & 7u) == kLitEntropyType) {
            const uint32_t bits = (static_cast<uint32_t>(chunk1[litHeaderAt + 1u]) << 24u) |
                                  (static_cast<uint32_t>(chunk1[litHeaderAt + 2u]) << 16u) |
                                  (static_cast<uint32_t>(chunk1[litHeaderAt + 3u]) << 8u) |
                                  static_cast<uint32_t>(chunk1[litHeaderAt + 4u]);
            const size_t srcSize = static_cast<size_t>(bits & 0x3ffffu);
            const size_t count =
                static_cast<size_t>(((bits >> 18u) |
                                     (static_cast<uint32_t>(firstByte) << 14u)) & 0x3ffffu) + 1u;
            if (srcSize < 2u || litHeaderAt + kLitHeaderSize + srcSize > chunk1.size() ||
                count == 0 || count > kChunkFrameMaxOutput) {
                return Pending("lit-framing", combined.size() * 8u,
                               "second chunk Lit source/symbol sizes are inconsistent");
            }
            secondClStart = (litHeaderAt + kLitHeaderSize) * 8u;
            secondHuffEnd = litHeaderAt + kLitHeaderSize + srcSize;
            secondCount = count;
        }
        }
        GeneralFullResult second = DecodeChunkCore(
            chunk1, static_cast<uint32_t>(chunk1Dst), 0, chunk1Flags,
            secondClStart, secondHuffEnd, secondCount, oracle, restart1,
            &combined, nullptr);
        if (second.status != GeneralFullResult::Status::Ok) {
            return second;
        }
        combined = std::move(second.output);
    }
    if (combined.size() != uncomp) {
        return Pending("output-size", combined.size() * 8u,
                       "two-chunk output size does not match the block size");
    }
    GeneralFullResult result;
    result.status = GeneralFullResult::Status::Ok;
    result.stage = "complete";
    result.bitPos = payload.size() * 8u;
    result.output = std::move(combined);
    return result;
}

} // namespace Common::Pkg::Kraken
