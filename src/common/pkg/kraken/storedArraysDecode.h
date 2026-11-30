#ifndef KYTY_COMMON_PKG_KRAKEN_STORED_ARRAYS_DECODE_H_
#define KYTY_COMMON_PKG_KRAKEN_STORED_ARRAYS_DECODE_H_

// Original work for KytyPS5 (independent Kraken research track).
// SPDX-License-Identifier: GPL-2.0-only
//
// Standalone, clean-room decoder for the three stored (type-0 / memcpy)
// entropy arrays of the TABS target chunk (comp = 282).
//
// Provenance: the two stored-array header forms and the exact-size rule come
// only from this project's docs/pkg-kraken-format.md (section 4.2, format
// facts).  Byte ranges and output lengths come only from the numeric
// observations in the offline oracle notes.  No GPL-3.0 source was read,
// copied, ported or adapted.
//
// Scope: Cmd / Offs / Len stored arrays and a bounds-check of the trailing
// bit-packed region.  The Lit Huffman array, the contents of the trailing
// region and the LZ match loop are deliberately NOT interpreted.  Nothing
// here is wired into DecodeInnerBlock or any production path.

#include "common/pkg/packageError.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace Common::Pkg::Kraken {

// Observed byte geometry of the target payload (absolute, 0-based indices).
// These numbers are observations only; no payload byte is interpreted by them.
inline constexpr std::size_t kCmdBegin = 223;
inline constexpr std::size_t kCmdEnd = 242;
inline constexpr std::size_t kOffsBegin = 242;
inline constexpr std::size_t kOffsEnd = 256;
inline constexpr std::size_t kLenBegin = 256;
inline constexpr std::size_t kLenEnd = 275;
inline constexpr std::size_t kTrailingBegin = 275;
inline constexpr std::size_t kTrailingEnd = 282;

// Observed exact output lengths of the three arrays.
inline constexpr std::size_t kCmdCount = 16;
inline constexpr std::size_t kOffsCount = 11;
inline constexpr std::size_t kLenCount = 16;

struct StoredArraysResult {
    std::vector<uint8_t> cmd;             // exactly kCmdCount bytes
    std::vector<uint8_t> offs;            // exactly kOffsCount bytes
    std::vector<uint8_t> len;             // exactly kLenCount bytes
    std::span<const uint8_t> trailing;    // [275, 282), contents uninterpreted
};

// Decodes one stored entropy array starting at input[0].
// Short form: first byte has bit 7 set, 12-bit source length
// ((first & 0x0F) << 8) | input[1], 2-byte header.
// Long form: bit 7 clear, 18-bit length from input[0..2] & 0x3FFFF,
// 3-byte header.  Bits 4..6 of the first byte must select type 0 (stored).
// `out` is replaced with exactly `want` decoded bytes.  Any truncation,
// entropy-type mismatch, declared-size mismatch or overrun throws
// PkgError::Corrupt.  Returns the number of input bytes consumed.
std::size_t DecodeStoredArray(std::span<const uint8_t> input, std::size_t want,
                              std::vector<uint8_t>& out);

// Parses Cmd, Offs and Len from their observed byte ranges of `payload`.
// Each array must consume its whole range exactly, the payload must cover the
// trailing region, and the three counts must be 16/11/16.  Violations throw
// PkgError::Corrupt.  The trailing span is returned but never interpreted.
StoredArraysResult DecodeStoredArrays(std::span<const uint8_t> payload);

// General chained variant: parses the three stored arrays sequentially
// starting at byte offset `begin`, deriving each array's length from its own
// header (no observed byte ranges or counts).  The trailing region is
// everything after the third array.  Throws PkgError::Corrupt on truncation,
// a non-stored header, or an array that consumes past the payload.
StoredArraysResult DecodeStoredArraysChained(std::span<const uint8_t> payload,
                                             std::size_t begin);

// Decodes one stored array whose declared header length is authoritative
// (no expected count).  Returns bytes consumed including the header.
std::size_t DecodeStoredArrayDeclared(std::span<const uint8_t> input,
                                      std::vector<uint8_t>& out);


} // namespace Common::Pkg::Kraken

#endif /* KYTY_COMMON_PKG_KRAKEN_STORED_ARRAYS_DECODE_H_ */
