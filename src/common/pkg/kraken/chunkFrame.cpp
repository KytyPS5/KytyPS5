// Original work for KytyPS5 (independent Kraken research track, framing stage).
// SPDX-License-Identifier: GPL-2.0-only
// Designed from docs/pkg-kraken-format.md plus original design decisions.
// No code from ooz, SharpEmu, pkg-to-anyps5, PS5PCEM or LibProsperoPKG was
// read, copied, ported or adapted.

#include "common/pkg/kraken/chunkFrame.h"

namespace Common::Pkg::Kraken {

ChunkGeometry ParseChunkGeometry(uint32_t payloadSize, uint32_t evenComp,
                                  uint32_t uncompressedSize, uint32_t flags) {
    // The format allows at most two 128 KiB chunks per logical block.
    if (uncompressedSize > 2u * kChunkFrameMaxOutput) {
        PkgFail(PkgError::Corrupt, "Kraken block output exceeds two 128 KiB chunks");
    }

    ChunkGeometry geometry;
    geometry.flags0 = static_cast<uint8_t>(flags & 0x0Fu);
    geometry.flags1 = static_cast<uint8_t>((flags >> 4) & 0x0Fu);
    geometry.restart1 = ((flags >> 6) & 1u) != 0; // flag 0x40

    // A split is only meaningful when the output needs two chunks *and* the
    // stored payload actually has a second slice. EvenComp == 0, an EvenComp
    // that reaches the payload end, or a single-chunk-sized output all
    // collapse to one chunk; the recorded EvenComp is then ignored.
    const bool needsTwoChunks = uncompressedSize > kChunkFrameMaxOutput;
    const bool hasSplitPoint = evenComp != 0 && evenComp < payloadSize;
    geometry.split = needsTwoChunks && hasSplitPoint;

    if (!geometry.split) {
        geometry.comp0 = payloadSize;
        return geometry;
    }

    // EvenComp is strictly inside the payload here, so both slices are
    // non-empty and their sum is exactly the stored payload size.
    geometry.comp0 = evenComp;
    geometry.comp1 = payloadSize - evenComp;
    return geometry;
}

void CopySeed(std::span<const uint8_t> payload, std::span<uint8_t> dst) {
    if (payload.size() < kChunkFrameSeedSize) {
        PkgFail(PkgError::Corrupt, "Kraken chunk too short for an 8-byte seed");
    }
    if (dst.size() < kChunkFrameSeedSize) {
        PkgFail(PkgError::Corrupt, "Kraken destination too small for an 8-byte seed");
    }
    for (size_t i = 0; i < kChunkFrameSeedSize; ++i) {
        dst[i] = payload[i];
    }
}

uint8_t ParseExcessControl(uint8_t firstControlByte) {
    // No high bit: a plain chunk with no forward excess substream.
    if ((firstControlByte & 0x80u) == 0) {
        return 0;
    }
    // High bit set: the low six bits are the trailing-byte count. The
    // verified target has count 0 (control byte 0x80). A non-zero count asks
    // for the excess substream and its 0x1F continuation escape, which this
    // framing-only stage does not interpret.
    const uint8_t count = static_cast<uint8_t>(firstControlByte & 0x3Fu);
    if (count != 0) {
        PkgFail(PkgError::UnsupportedCompression,
                "Kraken newLZ excess substream with a non-zero count is not implemented");
    }
    return 0;
}

} // namespace Common::Pkg::Kraken
