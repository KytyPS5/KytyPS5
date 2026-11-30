#ifndef KYTY_COMMON_PKG_KRAKEN_CHUNK_FRAME_H_
#define KYTY_COMMON_PKG_KRAKEN_CHUNK_FRAME_H_

// Original work for KytyPS5 (independent Kraken research track, framing stage).
// SPDX-License-Identifier: GPL-2.0-only
// Designed from docs/pkg-kraken-format.md plus original design decisions.
// No code from ooz, SharpEmu, pkg-to-anyps5, PS5PCEM or LibProsperoPKG was
// read, copied, ported or adapted. Only the factual format notes and the
// verified TABS target geometry (comp=282, uncomp=478, flags=0x2,
// evenComp=282, single chunk, 8-byte seed, control 0x80 count 0) informed
// these interfaces.
//
// Pure, I/O-free helpers for the *framing* of a header-stripped inner-image
// Kraken block. All placement information comes from the caller (NAPS-derived
// sizes/flags), never from bytes inside the payload. Geometry mistakes are
// reported as PkgError::Corrupt; the only UnsupportedCompression raised here
// is for a newLZ payload feature this stage deliberately does not interpret
// (non-zero excess count), never for the outer framing itself.

#include "common/pkg/packageError.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace Common::Pkg::Kraken {

// One Kraken chunk produces at most 0x20000 bytes (128 KiB), so one logical
// 256 KiB block is at most two chunks. Named locally so this header does not
// depend on (or collide with) the stored-chunk stage's constant.
inline constexpr uint32_t kChunkFrameMaxOutput = 0x20000;
// Fixed width of the literal seed that prefixes a seeded newLZ chunk.
inline constexpr size_t kChunkFrameSeedSize = 8;

// Resolved framing of one logical block. `comp0`/`comp1` are *stored* byte
// counts: chunk 0 takes the first `comp0` bytes and chunk 1 the remainder
// (`comp1 == 0` means there is no second chunk). `flags0` is the low nibble
// of the flag byte and `flags1` the high nibble; `restart1` is the chunk-1
// restart bit (flag 0x40).
struct ChunkGeometry {
    bool split = false;
    uint32_t comp0 = 0;
    uint32_t comp1 = 0;
    uint8_t flags0 = 0;
    uint8_t flags1 = 0;
    bool restart1 = false;
};

// Derives the chunk framing from NAPS geometry. Bounds checks:
//   - an output larger than two 128 KiB chunks is corrupt;
//   - a genuine split needs EvenComp strictly inside the stored payload.
// Single-chunk collapse (verified on the TABS target): the block is one chunk
// when uncompressedSize <= 128 KiB, or EvenComp is 0, or EvenComp reaches the
// end of the payload. In that case the whole payload is chunk 0 and EvenComp
// is ignored (it has no second chunk to split against).
// Throws PkgError::Corrupt on inconsistent sizes; no payload bytes are read.
ChunkGeometry ParseChunkGeometry(uint32_t payloadSize, uint32_t evenComp,
                                  uint32_t uncompressedSize, uint32_t flags);

// Copies the fixed 8-byte literal seed from the front of a newLZ chunk into
// `dst` (the start of the output window). Throws PkgError::Corrupt if either
// span is shorter than the seed; no bytes beyond the seed are interpreted.
void CopySeed(std::span<const uint8_t> payload, std::span<uint8_t> dst);

// Reads the excess-framing control byte that follows the seed. Without the
// high bit there is no excess substream and the count is 0; with the high bit
// the count is the low six bits. A count of 0 is the verified TABS target.
// This stage only *reports* framing: a non-zero count would require reading
// the forward excess substream (length-escape values and the 0x1F
// continuation), which is deferred, so it raises UnsupportedCompression.
uint8_t ParseExcessControl(uint8_t firstControlByte);

} // namespace Common::Pkg::Kraken

#endif /* KYTY_COMMON_PKG_KRAKEN_CHUNK_FRAME_H_ */
