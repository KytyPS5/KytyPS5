#ifndef KYTY_COMMON_PKG_KRAKEN_FULL_BLOCK_DECODE_H_
#define KYTY_COMMON_PKG_KRAKEN_FULL_BLOCK_DECODE_H_

// Original work for KytyPS5 (independent Kraken research track).
// SPDX-License-Identifier: GPL-2.0-only
//
// Clean-room, STANDALONE experiment: one seeded, single-chunk newLZ block,
// decoded all the way to its output bytes.  Nothing here is wired into
// DecodeInnerBlock or any other production path.
//
// Provenance: the wire rules implemented here were recovered from byte
// inspection of build/kyty-target-comp282.bin plus the project's own format
// notes (docs/pkg-kraken-format.md).  Numeric metadata that the clean-room
// notes leave open (the observed Lit code-length table) is supplied as an
// explicitly labelled observation, not as compressed or decoded output.
// No GPL-3.0 code was copied, ported or adapted into this file.
//
// Scope: exactly one chunk (flags 0x02, evenComp >= payload size, uncomp <=
// 0x20000), one Huffman Lit array, three stored arrays, no excess values,
// no offset scaling and no packed-length 0xFF escapes.  Anything else stops
// with Status::Unsupported and an exact bit position; nothing is guessed.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace Common::Pkg::Kraken {

struct FullBlockDecodeResult {
    enum class Status : uint8_t { Ok, Corrupt, Unsupported };

    Status status = Status::Corrupt;
    std::string stage;      // where decoding stopped
    size_t bitPos = 0;      // exact bit position of the stop, when meaningful
    std::string detail;     // human-readable reason (no guessed values)

    size_t litCount = 0;
    size_t cmdCount = 0;
    size_t offCount = 0;
    size_t lenCount = 0;
    size_t written = 0;
};

// Decodes `payload` into `out` (exactly `uncomp` bytes on success).
// Returns true only for Status::Ok; on failure `out` is left untouched and
// `result` names the stage, bit and reason.  Bounds checks precede every
// span access; no field is fabricated.
bool DecodeFullSingleChunk(std::span<const uint8_t> payload, uint32_t uncomp,
                           std::vector<uint8_t>& out,
                           FullBlockDecodeResult& result);

} // namespace Common::Pkg::Kraken

#endif /* KYTY_COMMON_PKG_KRAKEN_FULL_BLOCK_DECODE_H_ */
