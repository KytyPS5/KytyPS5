#ifndef KYTY_COMMON_PKG_KRAKEN_CODE_LENGTHS_NEW_H_
#define KYTY_COMMON_PKG_KRAKEN_CODE_LENGTHS_NEW_H_

// Original work for KytyPS5 (independent Kraken research track).
// No code from ooz, pkg-to-anyps5, PS5PCEM, LibProsperoPKG or any GPL-3.0
// licensed source was read, copied, ported or adapted. All field names and
// layout decisions below are this project's own scaffolding, not a claim
// about the on-wire format.
//
// Code-length section plumbing for Huffman entropy arrays. Two things are
// separated here on purpose:
//
//   * LOCATION, which is documented: docs/pkg-kraken-format.md §4.1/§4.3 give
//     the entropy-array type in bits 4..6, the form selector in bit 7, and the
//     header sizes (3 bytes for compact, 5 bytes for long Huffman headers).
//     This code locates the first bit after that header.
//
//   * SEMANTICS, which are NOT documented: §4.4 and open question §8.9 leave
//     the Rice parameter, the fluff/range tables, the alphabet size and the
//     new/old signal bit unresolved. This code therefore never guesses a
//     length. The old run-length form is delegated to huffmanTables.* (reused
//     verbatim via #include); the new form stops at the exact bit where the
//     unknown starts and reports it with PkgError::UnsupportedCompression.

#include "common/pkg/kraken/bitReader.h"
#include "common/pkg/kraken/huffmanTables.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace Common::Pkg::Kraken {

// Placeholder for the header values a future new-form reader will need.
// Every field is a DESIGN PLACEHOLDER: the defaults are neutral (zero/false)
// and must not be interpreted as recovered format facts.
struct NewFormParams {
    // UNKNOWN: Golomb-Rice parameter (number of low bits stored directly,
    // conventionally "k"). Width and bit position of this field on the wire
    // are not documented; uint8_t is chosen only as a comfortable container.
    uint8_t riceBits = 0;

    // UNKNOWN: whether a "fluff" refinement table is present, and which bit
    // signals it. No bit position is asserted here.
    bool hasFluff = false;

    // UNKNOWN: number of entries in the fluff table. Only a plausible
    // container type is given; neither the count nor its encoding is known.
    uint8_t fluffCount = 0;

    // UNKNOWN: number of entries in the "range" table that maps Rice
    // residuals to exact code lengths. Encoding and order are open.
    uint8_t rangeCount = 0;

    // UNKNOWN: size of the code-length alphabet the tables describe. The old
    // form uses 16 symbols in this project, but no source confirms the new
    // form shares that size.
    uint8_t alphabetSize = 0;

    // Diagnostic only: bit position where the new-form reader stopped. It is
    // filled in by ParseNewFormHeader(bits, params); it is never a decoded
    // format field.
    size_t headerBitOffset = 0;
};

// Absolute number of bits consumed from `bits`' byte stream. Derived only
// from ForwardBitReader::BytePos() and BitsBuffered(); it reads no bytes.
//   consumed = m_byte * 8 - m_available
size_t AbsoluteBitPos(const ForwardBitReader& bits);

// Render an absolute bit position as, e.g.,
//   "byte 14 (0x0e), bit 1, absolute bit 113"
// Used in UnsupportedCompression messages so a caller can see exactly where
// a decode stopped. Formats the position only; it asserts no format fact.
std::string FormatBitPosition(size_t absoluteBit);

// Result of locating an entropy-array header. Only the header SIZE is
// determined; the 10/10 or 18/18 size fields inside it are deliberately NOT
// decoded, because their bit placement is an open question (§8.8).
struct EntropyArrayHeaderInfo {
    uint8_t firstByte = 0;       // raw first byte of the entropy array
    uint8_t type = 0;            // (firstByte >> 4) & 7
    bool longForm = false;       // bit 7 clear => long form (project
                                 // convention, matching entropyArray.cpp's
                                 // stored-array form selector)
    size_t headerBytes = 0;      // 2/3 (stored) or 3/5 (Huffman); 0 = rejected
    bool hasCodeLengths = false; // true for Huffman2 / Huffman4
    size_t codeLengthStartBit = 0;
};

// Reads the first byte of the entropy array at `bits`, skips the rest of the
// documented header, and reports where the code-length section begins.
// Stored short (2-byte) / long (3-byte) forms are recognised and skipped;
// Huffman2/4 use the documented 3-byte compact / 5-byte long headers.
// No size field is interpreted and no code length is guessed.
// Throws PkgError::Corrupt on truncation and UnsupportedCompression for
// entropy types other than 0, 2 and 4.
EntropyArrayHeaderInfo ReadEntropyArrayHeader(ForwardBitReader& bits);

// Diagnostic trace of one code-length section attempt. Every field records
// only bits actually consumed; nothing is inferred about a new-form table.
struct NewFormProbe {
    size_t sectionStartBit = 0;
    bool selectorRead = false;
    CodeLengthForm form = CodeLengthForm::NewGolomb;
    size_t stopBit = 0;
    const char* stopReason = "";

    // e.g. "new-form code lengths unsupported at byte 14 (0x0e), bit 1,
    // absolute bit 113; decoded so far: section started at byte 14 (0x0e),
    // bit 0, absolute bit 112; form selector = NewGolomb; ..."
    std::string Describe() const;
};

// Reads the one-bit form selector (reusing ReadCodeLengthForm from
// huffmanTables.h) and dispatches:
//   * OldRunLength: fully decoded by ParseCodeLengths, `count` lengths
//     returned in the vector.
//   * NewGolomb: consumes ONLY the selector bit, fills `probe`, and throws
//     PkgError::UnsupportedCompression with the exact stop byte/bit and a
//     list of what was decoded so far. No Rice/fluff/range field is guessed.
// Truncation of the selector throws PkgError::Corrupt. `probe` may be null.
std::vector<uint8_t> ParseCodeLengthSection(ForwardBitReader& bits, size_t count,
                                            NewFormProbe* probe = nullptr);

// Bounds-checked entry point for the bare new-form header.
//
// Behaviour:
//   * verifies that at least 8 bits remain, so a future header has a whole
//     byte to read from; a truncated stream fails with PkgError::Corrupt;
//   * consumes NO bits and fills NO fields, because every bit position and
//     field meaning is UNKNOWN;
//   * then fails with PkgError::UnsupportedCompression, naming the exact
//     byte/bit position where the new-form header begins.
//
// No bits are ever Consume()d: the validation may only refill the reader's
// internal window, which is an implementation detail.
void ParseNewFormHeader(ForwardBitReader& bits);

// Variant that records the stop position in `params.headerBitOffset`. All
// other NewFormParams fields are left untouched because they are UNKNOWN.
// Otherwise it has exactly the same behaviour as the one-argument form.
void ParseNewFormHeader(ForwardBitReader& bits, NewFormParams& params);

} // namespace Common::Pkg::Kraken

#endif /* KYTY_COMMON_PKG_KRAKEN_CODE_LENGTHS_NEW_H_ */
