#ifndef KYTY_COMMON_PKG_KRAKEN_HUFFMAN_TABLES_H_
#define KYTY_COMMON_PKG_KRAKEN_HUFFMAN_TABLES_H_

// Original work for KytyPS5 (independent Kraken research track, phase 2).
// SPDX-License-Identifier: GPL-2.0-only
// Designed from docs/pkg-kraken-format.md plus original design decisions.
// No code from ooz, SharpEmu, pkg-to-anyps5, PS5PCEM or LibProsperoPKG was
// read, copied, ported or adapted.

#include "common/pkg/kraken/bitReader.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace Common::Pkg::Kraken {

// The format notes describe two encodings for Huffman code lengths: an "old"
// run-length form and a "new" Golomb-Rice + fluff/ranges form. Only the old
// form is implemented here; the new form is explicitly deferred.
enum class CodeLengthForm : uint8_t {
    OldRunLength = 0, // supported
    NewGolomb = 1,    // deferred: PkgError::UnsupportedCompression
};

// Reads the one-bit form selector (own design: 0 = old run-length,
// 1 = new Golomb). Returns false on truncation.
bool ReadCodeLengthForm(ForwardBitReader& bits, CodeLengthForm& form);

// Parses `count` code lengths into `out` (0 denotes an unused symbol).
// The old run-length form is supported; the new Golomb form throws
// PkgException(UnsupportedCompression). Truncation or a run that would
// overrun `count` throws PkgException(Corrupt).
void ParseCodeLengths(ForwardBitReader& bits, CodeLengthForm form,
                      size_t count, std::vector<uint8_t>& out);

// Single-level canonical decode table. The format limits codes to 11 bits,
// so one 2^11 table is sufficient and keeps symbol decode to one lookup.
struct CanonicalLUT {
    static constexpr size_t MaxBits = 11;
    struct Entry {
        uint32_t symbol = 0;
        uint8_t length = 0; // 0 = invalid / no symbol on this prefix
    };
    std::vector<Entry> table; // exactly 1 << MaxBits entries when built
};

// Builds a canonical decode table from explicit per-symbol code lengths.
// Returns false when lengths are empty, exceed MaxBits, or over-subscribe the
// 11-bit code space.
bool BuildCanonicalLUT(std::span<const uint8_t> codeLengths, CanonicalLUT& out);

// Decodes exactly one symbol from `bits` using `lut`. Returns false on a
// truncated stream or an invalid code prefix.
bool DecodeSymbol(const CanonicalLUT& lut, ForwardBitReader& bits, uint32_t& symbol);

} // namespace Common::Pkg::Kraken

#endif /* KYTY_COMMON_PKG_KRAKEN_HUFFMAN_TABLES_H_ */
