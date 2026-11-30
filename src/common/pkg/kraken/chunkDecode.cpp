// Original work for KytyPS5 (independent Kraken research track, integration
// stage).
// SPDX-License-Identifier: GPL-2.0-only
// Designed from docs/pkg-kraken-format.md plus original design decisions.
// No code from ooz, SharpEmu, pkg-to-anyps5, PS5PCEM or LibProsperoPKG was
// read, copied, ported or adapted. No oracle output bytes are embedded and no
// newLZ bitstream is interpreted here.

#include "common/pkg/kraken/chunkDecode.h"

#include "common/pkg/kraken/chunkFrame.h"
#include "common/pkg/kraken/entropyArray.h"
#include "common/pkg/kraken/storedChunk.h"

#include <cinttypes>
#include <cstdio>
#include <limits>

namespace Common::Pkg::Kraken {
namespace {

// A newLZ refusal always carries the full framing geometry. That lets a caller
// identify the exact block from a log line without reading any payload bytes,
// and keeps the PENDING distinction explicit: this is a deliberate refusal,
// never a decoded result.
[[noreturn]] void FailNewLz(uint32_t comp, uint32_t uncomp, uint32_t flags,
                            uint32_t evenComp, const ChunkGeometry& geometry) {
	char message[288];
	std::snprintf(message, sizeof(message),
	              "Kraken newLZ unsupported (PENDING): comp=%" PRIu32
	              " uncomp=%" PRIu32 " flags=0x%02X evenComp=%" PRIu32
	              " split=%u comp0=%" PRIu32 " comp1=%" PRIu32
	              " flags0=0x%02X flags1=0x%02X restart1=%u",
	              comp, uncomp, static_cast<unsigned>(flags & 0xFFu), evenComp,
	              geometry.split ? 1u : 0u, geometry.comp0, geometry.comp1,
	              static_cast<unsigned>(geometry.flags0),
	              static_cast<unsigned>(geometry.flags1),
	              geometry.restart1 ? 1u : 0u);
	PkgFail(PkgError::UnsupportedCompression, message);
}

// Output span each chunk is entitled to, per the chunkFrame one-/two-chunk
// decision. A verbatim chunk (stored length == output length) is never a newLZ
// path even when its flag bit is set, so this is what the refusal test compares
// the stored lengths against.
struct ChunkOutputs {
	uint32_t chunk0 = 0;
	uint32_t chunk1 = 0;
};

ChunkOutputs OutputsFor(const ChunkGeometry& geometry, uint32_t uncompSize) {
	ChunkOutputs outputs;
	if (!geometry.split) {
		outputs.chunk0 = uncompSize;
		return outputs;
	}
	outputs.chunk0 = kChunkFrameMaxOutput;
	outputs.chunk1 = uncompSize - kChunkFrameMaxOutput;
	return outputs;
}

} // namespace

std::vector<uint8_t> DecodeChunk(std::span<const uint8_t> payload,
                                 uint32_t uncompSize, uint32_t flags,
                                 uint32_t evenComp) {
	if (payload.size() > std::numeric_limits<uint32_t>::max()) {
		PkgFail(PkgError::Corrupt, "Kraken stored payload exceeds 4 GiB");
	}
	const uint32_t comp = static_cast<uint32_t>(payload.size());

	StoredChunkInfo info;
	info.payloadSize = comp;
	info.uncompressedSize = uncompSize;
	info.flags = flags;
	info.evenComp = evenComp;

	std::vector<uint8_t> dst(uncompSize);

	// Sparse blocks carry no stored bytes and no chunk to classify; the
	// stored-chunk stage zero-fills them. This must precede newLZ detection,
	// otherwise an (irrelevant) newLZ flag on a sparse block would be refused.
	if (payload.empty()) {
		DecodeStoredChunks(info, payload, dst);
		return dst;
	}

	// Framing is the read-only authority for the one-/two-chunk decision and
	// for the per-chunk flag nibbles used below.
	const ChunkGeometry geometry =
	    ParseChunkGeometry(comp, evenComp, uncompSize, flags);
	const ChunkOutputs outputs = OutputsFor(geometry, uncompSize);

	const bool lz0 = (geometry.flags0 & kNewLzBit) != 0 &&
	                 geometry.comp0 != outputs.chunk0;
	const bool lz1 = geometry.split && (geometry.flags1 & kNewLzBit) != 0 &&
	                 geometry.comp1 != outputs.chunk1;
	if (lz0 || lz1) {
		FailNewLz(comp, uncompSize, flags, evenComp, geometry);
	}

	// Supported paths (verbatim copy and bare entropy arrays, including the
	// two-chunk split) are handled by the read-only stored-chunk stage, which
	// dispatches bare arrays through entropyArray. Unsupported entropy types
	// keep their geometry-augmented context rather than being guessed at.
	DecodeStoredChunks(info, payload, dst);
	return dst;
}

} // namespace Common::Pkg::Kraken
