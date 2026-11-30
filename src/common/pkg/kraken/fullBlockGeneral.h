#ifndef KYTY_COMMON_PKG_KRAKEN_FULL_BLOCK_GENERAL_H_
#define KYTY_COMMON_PKG_KRAKEN_FULL_BLOCK_GENERAL_H_

// Original work for KytyPS5 (independent Kraken research track).
// No code from ooz, SharpEmu, pkg-to-anyps5, PS5PCEM, LibProsperoPKG or any
// GPL-3.0 licensed source was read, copied, ported or adapted.
//
// Full decode of ONE seeded, single-chunk newLZ block (the TABS target block)
// using ONLY general code and pre-existing independent components:
//
//   * codeLengthsOldForm.*   - general, table-free old-rle code-length reader;
//   * huffmanTables.h        - unchanged BuildCanonicalLUT;
//   * storedArraysDecode.h   - Cmd / Offs / Len stored arrays and trailing span;
//   * chunkFrame.h           - geometry, seed and excess-control helpers.
//
// There is no hard-coded per-symbol length table, no oracle code, no hash and
// no output byte in this module.  Expected numbers are supplied by an external
// harness (in /tmp) and are used for equality assertions only: they never seed
// a LUT, never feed a match and never repair a parsed value.  A divergence at
// any stage returns Status::Pending with the exact stage, bit and index.
//
// This is a standalone experiment.  It is NOT wired into DecodeInnerBlock and
// makes no boot/run claim.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace Common::Pkg::Kraken {

// Comparison-only expectations.  An empty span disables that assertion.
struct GeneralOracle {
    // 256 entries: index = symbol, value = expected code length (0 = unused).
    std::span<const uint8_t> codeLengths256;
};

struct GeneralFullResult {
    enum class Status : uint8_t { Ok, Pending };

    Status status = Status::Pending;
    std::string stage;   // "framing" | "code-lengths" | "lit-lut" |
                         // "lit-front" | "lit-mid" | "lit-back" | "arrays" |
                         // "trailing" | "match" | "output-size" | "complete"
    std::string detail;  // precise stop reason (no guessed value)

    size_t bitPos = 0;          // absolute bit where the stage stopped
    size_t codeLengthEndBit = 0;// absolute bit just past the code-length section
    size_t firstDiffIndex = 0;  // first differing array entry on a mismatch
    int parsedValue = -1;       // -1 = no parsed value available
    int expectedValue = -1;     // -1 = no expected value available

    std::vector<uint8_t> codeLengths; // dense 256-entry parsed length table
    std::vector<uint8_t> literals;    // decoded Lit array (litCount bytes)
    std::vector<int32_t> offsets;     // negative byte distances from trailing
    std::vector<uint32_t> lengths;    // packed lengths expanded by +3
    std::vector<uint8_t> output;      // reconstructed block (uncomp bytes)

    size_t litCount = 0;
    size_t cmdCount = 0;
    size_t offCount = 0;
    size_t lenCount = 0;
    size_t frontBits = 0; // bits consumed by the forward Lit frontier
    size_t midBits = 0;   // bits consumed by the midpoint Lit frontier
    size_t backBits = 0;  // bits consumed by the backward Lit frontier
};

// Decode a single seeded newLZ chunk.
//
//   payload             header-stripped inner payload (282 bytes on the target);
//   uncomp, evenComp,   caller-supplied NAPS geometry, checked with the chunk
//   flags               framing helpers;
//   codeLengthStartBit  absolute bit of the old-rle selector (112 on target);
//   huffSrcEnd          exclusive byte end of the Lit Huffman source (223);
//   litCount            observed Lit array length (281): a framing fact, never
//                       an output byte or an oracle comparison value;
//   oracle              comparison-only numbers (may be empty).
//
// The code-length section end bit comes from the general parser.  The two
// midpoint bytes follow it at the next whole-byte boundary; the forward Lit
// frontier starts after those bytes.  No midpoint or split is guessed.
//
// Returns Status::Ok only when all stages pass, including the oracle
// comparison when supplied and output.size() == uncomp.  PkgExceptions are
// converted to Pending; none escapes.
GeneralFullResult DecodeFullBlockGeneral(std::span<const uint8_t> payload,
                                         uint32_t uncomp, uint32_t evenComp,
                                         uint8_t flags,
                                         size_t codeLengthStartBit,
                                         size_t huffSrcEnd, size_t litCount,
                                         const GeneralOracle& oracle);

} // namespace Common::Pkg::Kraken

#endif /* KYTY_COMMON_PKG_KRAKEN_FULL_BLOCK_GENERAL_H_ */
