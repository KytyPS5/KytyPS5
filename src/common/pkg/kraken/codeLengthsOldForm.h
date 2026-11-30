#ifndef KYTY_COMMON_PKG_KRAKEN_CODE_LENGTHS_OLD_FORM_H_
#define KYTY_COMMON_PKG_KRAKEN_CODE_LENGTHS_OLD_FORM_H_

// Original work for KytyPS5 (independent Kraken research track).
// No code from ooz, SharpEmu, pkg-to-anyps5, PS5PCEM, LibProsperoPKG or any
// GPL-3.0 licensed source was read, copied, ported or adapted.
//
// GENERAL old-form run-length code-length section reader.
//
// This module was derived ONLY from black-box observations recorded in the
// project's own field-level trace (build/kyty-codelen-trace.md): bit positions,
// consumed-bit counts and decoded values.  No expected 43-entry table, no
// per-symbol length and no oracle value is embedded here; the code-length
// value is computed from the bitstream plus the adaptive state recovered from
// those observations.
//
// Verified field order (all fields are MSB-first within the byte stream, as
// observed at absolute bit 112 of the TABS target):
//
//   [variant 1 bit: 0 = old]                 rel 1
//   [old sub-selector 1 bit: 1 = old-rle]    rel 2
//   [forced 2 bits]                          rel 3..4
//   [skip flag 1 bit]                        rel 5
//   then repeated blocks:
//     [skip count: 2*(clz+1) bits, value-1]  -> symbol advances
//     [run count n: same variable encoding]  -> n code lengths follow
//     [n code lengths, each with its own variable-width encoding]
//   a final skip count that advances the cursor to symbol >= 256 terminates
//   the section.  On the TABS target the section ends at absolute bit 335.
//
// Recovered code-length value (exact on all 43 observed entries, no table):
//   lz  = leading zeros of the current bit window
//   v   = read(lz + forced + 1) bits, MSB-first
//   vv  = v + (lz - 1) * (1 << forced)
//   d   = zig-zag(vv): vv even -> vv/2, vv odd -> -(vv+1)/2
//   len = clamp(((avg + 2) >> 2) + d, 1, 11)
//   avg = len + ((3*avg + 2) >> 2), with avg starting at 32
//
// Unobserved branches (variant != old, old sub-selector != old-rle, skip flag
// != 0, or a field wider than 32 bits) stop with UnsupportedCompression at the
// exact bit where the branch was detected.  Truncation / overrun stop with
// Corrupt.  No bit position is guessed and no length is fabricated.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace Common::Pkg::Kraken {

// One decoded (symbol, code-length) pair, in wire order.
struct OldFormCodeLengthEntry {
    size_t symbol = 0;
    uint8_t length = 0;
};

struct OldFormCodeLengthResult {
    size_t startBit = 0; // absolute bit of the variant selector
    size_t endBit = 0;   // absolute bit just past the terminating skip
    uint32_t forced = 0; // 2-bit "forced" header value
    bool skipFlag = false;
    std::vector<OldFormCodeLengthEntry> entries;

    // e.g. "43 entries; start byte 14 (0x0e), bit 0, absolute bit 112;
    // end byte 41 (0x29), bit 7, absolute bit 335".
    std::string Describe() const;
};

// Parse the whole old-rle section beginning at absolute bit `startBit`.
// Returns the decoded pairs and the exact end bit.  Throws PkgException:
//  * Corrupt                - truncated field or symbol >= 256 inside a run
//  * UnsupportedCompression - an unobserved branch/width (with bit position)
OldFormCodeLengthResult ParseCodeLengthsOldForm(std::span<const uint8_t> data,
                                                size_t startBit);

// Spellings used by callers that prefer the noun-first naming.
inline OldFormCodeLengthResult ParseOldFormCodeLengths(
    std::span<const uint8_t> data, size_t startBit) {
    return ParseCodeLengthsOldForm(data, startBit);
}
inline OldFormCodeLengthResult ParseOldFormCodeLengthSection(
    std::span<const uint8_t> data, size_t startBit) {
    return ParseCodeLengthsOldForm(data, startBit);
}

// Convenience: dense 256-entry table (0 = unused symbol) built from the pairs.
std::vector<uint8_t> ParseOldFormCodeLengthTable(std::span<const uint8_t> data,
                                                 size_t startBit);

// Convenience: just the length values in ascending symbol order (43 values on
// the TABS target).  Useful for straight equality assertions.
std::vector<uint8_t> ParseOldFormCodeLengthValues(std::span<const uint8_t> data,
                                                  size_t startBit);

// Render an absolute bit position as "byte N (0xhh), bit B, absolute bit A".
std::string FormatOldFormBitPosition(size_t absoluteBit);

} // namespace Common::Pkg::Kraken

#endif /* KYTY_COMMON_PKG_KRAKEN_CODE_LENGTHS_OLD_FORM_H_ */
