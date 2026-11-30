#ifndef KYTY_COMMON_PKG_KRAKEN_STORED_CHUNK_H_
#define KYTY_COMMON_PKG_KRAKEN_STORED_CHUNK_H_

// Original work for KytyPS5 (independent Kraken research track, next stage).
// SPDX-License-Identifier: GPL-2.0-only
// Designed from docs/pkg-kraken-format.md plus original design decisions.
// No code from ooz, SharpEmu, pkg-to-anyps5, PS5PCEM or LibProsperoPKG was
// read, copied, ported or adapted.
//
// Verified stored / bare-entropy chunk path for header-stripped inner-image
// blocks. newLZ chunks are reported as UnsupportedCompression together with
// their geometry instead of having their bitstream guessed at.

#include "common/pkg/packageError.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace Common::Pkg::Kraken {

// Maximum output of one Kraken chunk (128 KiB), per the format notes.
inline constexpr uint32_t kMaxChunkOutput = 0x20000;
// Bit inside a chunk's flag nibble that selects newLZ over a bare entropy array.
inline constexpr uint8_t kNewLzBit = 0x02;

// Geometry of one logical block, derived from the NAPS record and the
// file-offset table. The caller supplies `logical` only for diagnostics.
struct StoredChunkInfo {
	uint64_t logical = 0;          // Logical position of the block.
	uint32_t payloadSize = 0;      // Number of stored bytes available.
	uint32_t evenComp = 0;         // Stored length of chunk 0 (EvenComp).
	uint32_t uncompressedSize = 0; // Logical output size of the block.
	uint32_t flags = 0;            // kde_predictor | (shuffle_idx << 4).
};

// Resolved one-/two-chunk geometry. `flags0` is the low nibble of the flag
// byte, `flags1` the high nibble (so the restart bit becomes 0x04 there).
struct StoredChunkSplit {
	bool split = false;
	uint32_t comp0 = 0;
	uint32_t comp1 = 0;
	uint32_t uncomp0 = 0;
	uint32_t uncomp1 = 0;
	uint8_t flags0 = 0;
	uint8_t flags1 = 0;
};

// Derives the chunk split from (payloadSize, evenComp, uncompressedSize,
// flags). For one chunk the whole payload belongs to chunk 0; for two chunks
// chunk 0 takes the first `evenComp` stored bytes and chunk 1 the remainder.
// Throws PkgError::Corrupt on inconsistent sizes.
StoredChunkSplit ParseStoredChunkSplit(const StoredChunkInfo& info);

// Decodes one logical block into `dst`, which must have exactly
// `info.uncompressedSize` bytes, and `payload`, which must have exactly
// `info.payloadSize` bytes. Verified paths, in order:
//   - no stored bytes: sparse block, destination is zero-filled;
//   - comp == uncomp for a chunk: verbatim copy, regardless of the newLZ bit;
//   - bare entropy array: dispatched through DecodeEntropyArray, with exact
//     output size and full input consumption checked;
//   - newLZ flag set on a non-verbatim chunk: UnsupportedCompression with the
//     logical position, chunk size and flag nibble attached to the message.
// Throws PkgError::Corrupt for inconsistent geometry or array sizes.
void DecodeStoredChunks(const StoredChunkInfo& info,
                        std::span<const uint8_t> payload,
                        std::span<uint8_t> dst);

} // namespace Common::Pkg::Kraken

#endif /* KYTY_COMMON_PKG_KRAKEN_STORED_CHUNK_H_ */
