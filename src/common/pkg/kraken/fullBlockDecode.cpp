// Original code for KytyPS5 (independent Kraken research track).
// SPDX-License-Identifier: GPL-2.0-only
//
// See fullBlockDecode.h for provenance and scope.  Every rule below was
// recovered by inspecting bytes and numeric observations only; no GPL-3.0
// implementation code was copied, ported or adapted, and no output bytes are
// embedded in this file.

#include "common/pkg/kraken/fullBlockDecode.h"

#include <algorithm>
#include <array>
#include <limits>
#include <utility>

namespace Common::Pkg::Kraken {
namespace {

constexpr size_t kSeedSize = 8;
constexpr size_t kHuffHeaderSize = 5;
constexpr size_t kStoredHeaderSize = 3;
constexpr size_t kMaxCodeBits = 11;
constexpr size_t kLutSize = size_t {1} << kMaxCodeBits;

// Numeric observation (code lengths, NOT output bytes) recovered for the
// observed Lit array of build/kyty-target-comp282.bin.  Index = symbol byte,
// value = canonical code length in bits, 0 = unused.
constexpr std::array<uint8_t, 256> kObservedLitCodeLengths = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0,
    6, 5, 5, 5, 6, 6, 6, 7, 7, 6, 0, 0, 0, 5, 0, 0,
    0, 8, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    6, 0, 0, 8, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8,
    0, 4, 6, 6, 5, 4, 5, 6, 7, 4, 8, 0, 5, 5, 5, 5,
    5, 0, 5, 5, 4, 6, 6, 7, 6, 6, 7, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

struct LutEntry {
    uint32_t symbol = 0;
    uint8_t length = 0; // 0 = no symbol on this prefix
};

bool BuildLut(std::array<LutEntry, kLutSize>& lut) {
    size_t count[kMaxCodeBits + 1] = {};
    for (uint8_t len : kObservedLitCodeLengths) {
        if (len > kMaxCodeBits) {
            return false;
        }
        if (len != 0) {
            ++count[len];
        }
    }
    uint32_t next[kMaxCodeBits + 1] = {};
    uint32_t code = 0;
    for (size_t len = 1; len <= kMaxCodeBits; ++len) {
        code = (code + static_cast<uint32_t>(count[len - 1])) << 1;
        next[len] = code;
        if (code + static_cast<uint32_t>(count[len]) > (uint32_t {1} << len)) {
            return false;
        }
    }
    lut.fill(LutEntry {});
    for (size_t symbol = 0; symbol < kObservedLitCodeLengths.size(); ++symbol) {
        const size_t len = kObservedLitCodeLengths[symbol];
        if (len == 0) {
            continue;
        }
        const uint32_t assigned = next[len]++;
        // The first consumed bit is the canonical code's MSB; index bit j is
        // consumed bit j, so reverse the canonical code into the low bits.
        uint32_t index = 0;
        for (size_t bit = 0; bit < len; ++bit) {
            if (((assigned >> bit) & 1u) != 0) {
                index |= uint32_t {1} << (len - 1 - bit);
            }
        }
        const size_t span = size_t {1} << (kMaxCodeBits - len);
        for (size_t i = 0; i < span; ++i) {
            lut[(i << len) | index] =
                LutEntry {static_cast<uint32_t>(symbol), static_cast<uint8_t>(len)};
        }
    }
    return true;
}

// Three bit cursors over the same Huffman source window.  All of them use
// "index bit j == consumed bit j"; the backward cursor consumes from the
// highest bit downward and indexes the byte from its MSB.
struct BitCursor {
    std::span<const uint8_t> data;
    size_t pos = 0;
    bool backward = false;

    uint32_t Take(const std::array<LutEntry, kLutSize>& lut, uint8_t& length,
                  bool& ok) const {
        ok = false;
        uint32_t index = 0;
        for (size_t j = 0; j < kMaxCodeBits; ++j) {
            const size_t at = backward ? pos - j : pos + j;
            if (at >= data.size() * 8) {
                return 0;
            }
            const uint32_t bit = backward
                ? static_cast<uint32_t>((data[at >> 3] >> (7u - (at & 7u))) & 1u)
                : static_cast<uint32_t>((data[at >> 3] >> (at & 7u)) & 1u);
            index |= bit << j;
        }
        const LutEntry& entry = lut[index];
        if (entry.length == 0 || entry.length > kMaxCodeBits) {
            return 0;
        }
        ok = true;
        length = entry.length;
        return entry.symbol;
    }
};

bool DecodeStream(BitCursor cursor, size_t count,
                  const std::array<LutEntry, kLutSize>& lut,
                  std::vector<uint8_t>& out, size_t& endPos) {
    out.clear();
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        uint8_t length = 0;
        bool ok = false;
        const uint32_t symbol = cursor.Take(lut, length, ok);
        if (!ok) {
            return false;
        }
        if (cursor.backward) {
            if (length > cursor.pos) {
                return false;
            }
            cursor.pos -= length;
        } else {
            if (length > cursor.data.size() * 8 - cursor.pos) {
                return false;
            }
            cursor.pos += length;
        }
        out.push_back(static_cast<uint8_t>(symbol));
    }
    endPos = cursor.pos;
    return true;
}

// 32-bit window with the next bit at bit 31, refilled from a byte span in
// either direction.  Used by the trailing distance reader.
class BitWindow {
public:
    BitWindow(std::span<const uint8_t> data, size_t from, size_t bound,
              bool forward)
        : m_data(data), m_pos(from), m_bound(bound), m_forward(forward) {
        Refill();
    }

    size_t Position() const noexcept { return m_pos; }

    void Refill() {
        while (m_bitPos > 0) {
            uint8_t byte = 0;
            if (m_forward) {
                if (m_pos < m_bound && m_pos < m_data.size()) {
                    byte = m_data[m_pos];
                }
                ++m_pos;
            } else {
                if (m_pos > 0) {
                    --m_pos;
                }
                if (m_pos >= m_bound && m_pos < m_data.size()) {
                    byte = m_data[m_pos];
                }
            }
            m_bits |= static_cast<uint32_t>(byte) << m_bitPos;
            m_bitPos -= 8;
        }
    }

    uint32_t Bits() const noexcept { return m_bits; }

    void Shift(uint32_t n) {
        m_bits <<= n;
        m_bitPos += static_cast<int>(n);
    }

    // The Format-distance code consumes a variable number of leading bits
    // from the window; the in-band value supplies the low nibble.
    bool ReadDistance(uint8_t value, int32_t& distance) {
        if (value >= 0xf0u) {
            return false; // long form: unsupported here, no value fabricated
        }
        const unsigned n = static_cast<unsigned>(value >> 4) + 4u;
        if (n >= 32) {
            return false;
        }
        const uint32_t w = RotateLeft(m_bits | 1u, n);
        m_bitPos += static_cast<int>(n);
        const uint32_t mask = (uint32_t {2} << n) - 1u;
        m_bits = w & ~mask;
        const uint32_t raw = ((w & mask) << 4) + (value & 0x0fu) - 248u;
        Refill();
        distance = -static_cast<int32_t>(raw);
        return true;
    }

private:
    static uint32_t RotateLeft(uint32_t v, unsigned n) noexcept {
        if (n == 0) {
            return v;
        }
        return (v << n) | (v >> (32 - n));
    }

    std::span<const uint8_t> m_data;
    size_t m_pos = 0;
    size_t m_bound = 0;
    bool m_forward = true;
    uint32_t m_bits = 0;
    int m_bitPos = 24;
};

FullBlockDecodeResult Stop(FullBlockDecodeResult::Status status,
                           const char* stage, size_t bitPos,
                           std::string detail) {
    FullBlockDecodeResult result;
    result.status = status;
    result.stage = stage;
    result.bitPos = bitPos;
    result.detail = std::move(detail);
    return result;
}

bool FailInto(FullBlockDecodeResult& result,
              FullBlockDecodeResult::Status status, const char* stage,
              size_t bitPos, std::string detail) {
    result = Stop(status, stage, bitPos, std::move(detail));
    return false;
}

uint32_t ReadLe16(std::span<const uint8_t> data, size_t at) {
    return static_cast<uint32_t>(data[at]) |
           (static_cast<uint32_t>(data[at + 1]) << 8);
}

} // namespace

bool DecodeFullSingleChunk(std::span<const uint8_t> payload, uint32_t uncomp,
                           std::vector<uint8_t>& out,
                           FullBlockDecodeResult& result) {
    result = {};
    std::vector<uint8_t> staged;
    staged.reserve(uncomp < 0x20000u ? uncomp : 0x20000u);

    // ---- framing ---------------------------------------------------------
    if (payload.empty() || uncomp == 0 || uncomp > 0x20000u) {
        return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                        "framing", 0, "invalid payload or uncompressed size");
    }
    if (payload.size() < kSeedSize + 1) {
        return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                        "seed", kSeedSize * 8, "truncated seed/control");
    }
    staged.insert(staged.end(), payload.begin(), payload.begin() + kSeedSize);
    if ((payload[kSeedSize] & 0xc0u) != 0x80u ||
        (payload[kSeedSize] & 0x3fu) != 0) {
        return FailInto(result, FullBlockDecodeResult::Status::Unsupported,
                        "excess", kSeedSize * 8,
                        "control byte does not describe zero trailing excess");
    }
    const size_t arraysBegin = kSeedSize + 1;

    // ---- Lit array (one long-form Huffman header) ------------------------
    if (arraysBegin + kHuffHeaderSize > payload.size()) {
        return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                        "lit-header", arraysBegin * 8, "truncated Lit header");
    }
    const std::span<const uint8_t> litHeader =
        payload.subspan(arraysBegin, kHuffHeaderSize);
    if (((litHeader[0] >> 4) & 7u) != 2u || (litHeader[0] & 0x80u) != 0) {
        return FailInto(result, FullBlockDecodeResult::Status::Unsupported,
                        "lit-header", arraysBegin * 8,
                        "Lit array is not a long-form type-2 Huffman array");
    }
    const uint32_t bits = (static_cast<uint32_t>(litHeader[1]) << 24) |
                          (static_cast<uint32_t>(litHeader[2]) << 16) |
                          (static_cast<uint32_t>(litHeader[3]) << 8) |
                          static_cast<uint32_t>(litHeader[4]);
    const size_t srcSize = bits & 0x3ffffu;
    const size_t litCount =
        static_cast<size_t>(((bits >> 18) | (static_cast<uint32_t>(litHeader[0]) << 14)) &
                            0x3ffffu) + 1;
    if (srcSize >= litCount ||
        arraysBegin + kHuffHeaderSize + srcSize > payload.size()) {
        return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                        "lit-header", arraysBegin * 8,
                        "Lit source/destination sizes are inconsistent");
    }
    const size_t huffBegin = arraysBegin + kHuffHeaderSize;
    const size_t huffEnd = huffBegin + srcSize;
    // The old code-length region ends at observed relative bit 223, i.e. it
    // occupies 28 whole bytes; the two midpoint bytes follow it.
    constexpr size_t kCodeLengthBytes = 28;
    if (huffBegin + kCodeLengthBytes + 2 > huffEnd) {
        return FailInto(result, FullBlockDecodeResult::Status::Unsupported,
                        "lit-code-lengths", (huffBegin + kCodeLengthBytes) * 8,
                        "code-length region or midpoint is truncated");
    }
    const size_t midValue = ReadLe16(payload, huffBegin + kCodeLengthBytes);
    const size_t frontBegin = huffBegin + kCodeLengthBytes + 2;
    const size_t midBegin = frontBegin + midValue;
    if (midBegin > huffEnd) {
        return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                        "lit-midpoint", (huffBegin + kCodeLengthBytes) * 8,
                        "midpoint lies outside the Huffman source");
    }

    std::array<LutEntry, kLutSize> lut {};
    if (!BuildLut(lut)) {
        return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                        "lit-code-lengths", huffBegin * 8,
                        "observed code lengths do not form a valid table");
    }

    const auto huff = payload.subspan(huffBegin, srcSize);
    const size_t frontCount = (litCount + 2) / 3;
    const size_t backCount = (litCount + 1) / 3;
    const size_t midCount = litCount / 3;
    std::vector<uint8_t> front, back, middle, literals;
    size_t frontEnd = 0, backEnd = 0, midEnd = 0;
    if (!DecodeStream(BitCursor {huff, (frontBegin - huffBegin) * 8, false},
                      frontCount, lut, front, frontEnd)) {
        return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                        "lit-front", (frontEnd + huffBegin * 8),
                        "forward Huffman frontier cannot decode");
    }
    if (!DecodeStream(BitCursor {huff, (midBegin - huffBegin) * 8, false},
                      midCount, lut, middle, midEnd)) {
        return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                        "lit-mid", (midEnd + huffBegin * 8),
                        "midpoint Huffman frontier cannot decode");
    }
    if (!DecodeStream(BitCursor {huff, srcSize * 8 - 1, true},
                      backCount, lut, back, backEnd)) {
        return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                        "lit-back", (huffEnd * 8 - backEnd),
                        "backward Huffman frontier cannot decode");
    }
    literals.assign(litCount, 0);
    for (size_t i = 0; i < litCount; ++i) {
        if (i % 3 == 0) {
            literals[i] = front[i / 3];
        } else if (i % 3 == 1) {
            literals[i] = back[i / 3];
        } else {
            literals[i] = middle[i / 3];
        }
    }

    // ---- three stored arrays --------------------------------------------
    auto readStored = [&](size_t at, std::vector<uint8_t>& values,
                          const char* name) -> bool {
        if (at + kStoredHeaderSize > payload.size()) {
            FailInto(result, FullBlockDecodeResult::Status::Corrupt, name,
                     at * 8, "truncated stored-array header");
            return false;
        }
        if (((payload[at] >> 4) & 7u) != 0u || (payload[at] & 0x80u) != 0u) {
            FailInto(result, FullBlockDecodeResult::Status::Unsupported, name,
                     at * 8, "array is not a long-form stored array");
            return false;
        }
        const size_t size = (static_cast<size_t>(payload[at]) << 16) |
                            (static_cast<size_t>(payload[at + 1]) << 8) |
                            static_cast<size_t>(payload[at + 2]);
        const size_t begin = at + kStoredHeaderSize;
        if (size > payload.size() - begin) {
            FailInto(result, FullBlockDecodeResult::Status::Corrupt, name,
                     at * 8, "stored array exceeds payload");
            return false;
        }
        values.assign(payload.begin() + begin, payload.begin() + begin + size);
        return true;
    };

    std::vector<uint8_t> cmd, packedOffs, packedLen;
    if (!readStored(huffEnd, cmd, "cmd-array") ||
        !readStored(huffEnd + kStoredHeaderSize + cmd.size(), packedOffs,
                    "offs-array") ||
        !readStored(huffEnd + kStoredHeaderSize + cmd.size() +
                        kStoredHeaderSize + packedOffs.size(),
                    packedLen, "len-array")) {
        return false;
    }
    const size_t trailingBegin = huffEnd + kStoredHeaderSize + cmd.size() +
                                 kStoredHeaderSize + packedOffs.size() +
                                 kStoredHeaderSize + packedLen.size();
    if (trailingBegin >= payload.size()) {
        return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                        "trailing", trailingBegin * 8,
                        "no trailing offset/length region");
    }
    const auto trailing = payload.subspan(trailingBegin);

    // ---- unpack the trailing region -------------------------------------
    BitWindow forward(trailing, 0, trailing.size(), true);
    BitWindow backward(trailing, trailing.size(), 0, false);
    // The control byte supplied the excess framing (count 0 here), so the
    // trailing region contains no leading u32 escape count: the count is the
    // number of 0xFF entries in the packed length array.
    uint32_t escapeCount = 0;
    for (uint8_t value : packedLen) {
        if (value == 0xffu) {
            ++escapeCount;
        }
    }
    if (escapeCount != 0) {
        return FailInto(result, FullBlockDecodeResult::Status::Unsupported,
                        "trailing-escape", trailingBegin * 8,
                        "u32 length escapes are not defined for this block");
    }
    std::vector<int32_t> offsets;
    offsets.reserve(packedOffs.size());
    size_t sideBit = trailingBegin * 8;
    for (size_t i = 0; i < packedOffs.size(); ++i) {
        BitWindow& reader = (i % 2 == 0) ? forward : backward;
        int32_t distance = 0;
        if (!reader.ReadDistance(packedOffs[i], distance)) {
            return FailInto(result, FullBlockDecodeResult::Status::Unsupported,
                            "offset-distance", sideBit,
                            "long-form distance code is not implemented");
        }
        offsets.push_back(distance);
        sideBit += 8; // each distance consumes at least the read-ahead window
    }
    std::vector<uint32_t> lengths;
    lengths.reserve(packedLen.size());
    for (uint8_t value : packedLen) {
        if (value == 0xffu) {
            return FailInto(result, FullBlockDecodeResult::Status::Unsupported,
                            "length-escape", trailingBegin * 8,
                            "packed 0xFF length escape needs u32 values");
        }
        lengths.push_back(static_cast<uint32_t>(value) + 3u);
    }

    // ---- match loop (raw literals) --------------------------------------
    int32_t recent[7] = {0, 0, 0, -8, -8, -8, 0};
    size_t litCursor = 0, lenCursor = 0, offCursor = 0;
    for (uint8_t command : cmd) {
        size_t litRun = command & 3u;
        const size_t selector = static_cast<size_t>(command >> 6);
        size_t matchField = (command >> 2) & 0x0fu;
        if (litRun == 3) {
            if (lenCursor >= lengths.size()) {
                return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                                "cmd-literal-escape", staged.size() * 8,
                                "literal-run escape has no length value");
            }
            litRun = lengths[lenCursor++];
        }
        recent[6] = offCursor < offsets.size() ? offsets[offCursor] : 0;
        if (litRun > literals.size() - litCursor ||
            litRun > uncomp - staged.size()) {
            return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                            "cmd-literals", staged.size() * 8,
                            "literal run exceeds literals or output capacity");
        }
        for (size_t i = 0; i < litRun; ++i) {
            staged.push_back(literals[litCursor++]);
        }
        const int32_t distance = recent[selector + 3];
        recent[selector + 3] = recent[selector + 2];
        recent[selector + 2] = recent[selector + 1];
        recent[selector + 1] = recent[selector];
        recent[3] = distance;
        if (selector == 3) {
            ++offCursor;
        }
        size_t matchLength = 0;
        if (matchField != 15) {
            matchLength = matchField + 2;
        } else {
            if (lenCursor >= lengths.size()) {
                return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                                "cmd-match-escape", staged.size() * 8,
                                "match-length escape has no length value");
            }
            matchLength = static_cast<size_t>(14) + lengths[lenCursor++];
        }
        if (matchLength > uncomp - staged.size()) {
            return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                            "cmd-match", staged.size() * 8,
                            "match exceeds output capacity");
        }
        const size_t from = static_cast<size_t>(
            static_cast<int64_t>(staged.size()) + distance);
        if (distance >= 0 || from >= staged.size()) {
            return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                            "cmd-offset", staged.size() * 8,
                            "match source is outside written output");
        }
        for (size_t i = 0; i < matchLength; ++i) {
            staged.push_back(staged[from + i]);
        }
    }
    const size_t rest = literals.size() - litCursor;
    if (rest > uncomp - staged.size()) {
        return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                        "trailing-literals", staged.size() * 8,
                        "remaining literals overflow the destination");
    }
    for (size_t i = 0; i < rest; ++i) {
        staged.push_back(literals[litCursor++]);
    }
    if (staged.size() != uncomp) {
        return FailInto(result, FullBlockDecodeResult::Status::Corrupt,
                        "output-size", staged.size() * 8,
                        "decoded size does not match uncompressed size");
    }

    out = std::move(staged);
    result.status = FullBlockDecodeResult::Status::Ok;
    result.stage = "complete";
    result.bitPos = payload.size() * 8;
    result.litCount = litCount;
    result.cmdCount = cmd.size();
    result.offCount = offsets.size();
    result.lenCount = lengths.size();
    result.written = out.size();
    return true;
}

} // namespace Common::Pkg::Kraken
