// Original work for KytyPS5 (independent Kraken research track, next stage).
// SPDX-License-Identifier: GPL-2.0-only
// Designed from docs/pkg-kraken-format.md plus original design decisions.
// No code from ooz, SharpEmu, pkg-to-anyps5, PS5PCEM or LibProsperoPKG was
// read, copied, ported or adapted.

#include "common/pkg/kraken/storedChunk.h"

#include "common/pkg/kraken/entropyArray.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <string_view>
#include <vector>

namespace Common::Pkg::Kraken {
namespace {

[[noreturn]] void FailUnsupported(const StoredChunkInfo& info, uint32_t comp,
                                  uint8_t chunkFlags, std::string_view reason) {
	// Every unsupported path carries the caller's geometry, so a log line is
	// enough to identify the block without decoding any bitstream bytes.
	char message[192];
	std::snprintf(message, sizeof(message),
	              "Kraken %.*s unsupported: logical=%" PRIu64 " comp=%" PRIu32
	              " flags=0x%02X blockComp=%" PRIu32 " blockFlags=0x%02X",
	              static_cast<int>(reason.size()), reason.data(),
	              static_cast<uint64_t>(info.logical), comp,
	              static_cast<unsigned>(chunkFlags), info.payloadSize,
	              static_cast<unsigned>(info.flags & 0xFFu));
	PkgFail(PkgError::UnsupportedCompression, message);
}

void DecodeOneChunk(const StoredChunkInfo& info, std::span<const uint8_t> input,
                    size_t want, size_t outputOffset, uint8_t chunkFlags,
                    std::span<uint8_t> dst) {
	// Stored/verbatim wins over the newLZ bit: the comp == uncomp shortcut is
	// described independently of the codec flags in the format notes.
	if (input.size() == want) {
		std::copy(input.begin(), input.end(),
		          dst.begin() + static_cast<std::ptrdiff_t>(outputOffset));
		return;
	}
	if ((chunkFlags & kNewLzBit) != 0) {
		FailUnsupported(info, static_cast<uint32_t>(input.size()), chunkFlags, "newLZ chunk");
	}

	// Bare entropy array. Decode into a bounded temporary so a short array
	// cannot be spread over the block before its size is verified.
	std::vector<uint8_t> decoded;
	decoded.reserve(want);
	try {
		const size_t used = DecodeEntropyArray(input, want, decoded);
		if (used != input.size()) {
			PkgFail(PkgError::Corrupt, "bare entropy array leaves trailing stored bytes");
		}
	} catch (const PkgException& exception) {
		// A Huffman or tANS/RLE/recursive array is deferred rather than
		// guessed; keep the same context that the newLZ path reports.
		if (exception.Code() == PkgError::UnsupportedCompression) {
			FailUnsupported(info, static_cast<uint32_t>(input.size()), chunkFlags,
			                exception.what());
		}
		throw;
	}
	if (decoded.size() != want) {
		PkgFail(PkgError::Corrupt, "bare entropy array produced the wrong output size");
	}
	std::copy(decoded.begin(), decoded.end(),
	          dst.begin() + static_cast<std::ptrdiff_t>(outputOffset));
}

} // namespace

StoredChunkSplit ParseStoredChunkSplit(const StoredChunkInfo& info) {
	if (info.uncompressedSize > 2u * kMaxChunkOutput) {
		PkgFail(PkgError::Corrupt, "inner block uncompressed size exceeds two chunks");
	}

	StoredChunkSplit result;
	result.split = info.uncompressedSize > kMaxChunkOutput;
	result.uncomp0 = result.split ? kMaxChunkOutput : info.uncompressedSize;
	result.flags0 = static_cast<uint8_t>(info.flags & 0x0Fu);
	result.flags1 = static_cast<uint8_t>((info.flags >> 4) & 0x0Fu);
	if (!result.split) {
		// EvenComp has no second chunk to split against; the whole stored
		// payload belongs to chunk 0.
		result.comp0 = info.payloadSize;
		return result;
	}

	result.uncomp1 = info.uncompressedSize - kMaxChunkOutput;
	if (info.evenComp == 0 || info.evenComp > info.payloadSize) {
		PkgFail(PkgError::Corrupt, "EvenComp is outside the stored payload");
	}
	result.comp0 = info.evenComp;
	result.comp1 = info.payloadSize - info.evenComp;
	if (result.comp1 == 0) {
		PkgFail(PkgError::Corrupt, "second chunk has no stored bytes");
	}
	return result;
}

void DecodeStoredChunks(const StoredChunkInfo& info,
                        std::span<const uint8_t> payload,
                        std::span<uint8_t> dst) {
	if (dst.size() != info.uncompressedSize) {
		PkgFail(PkgError::Corrupt, "destination size does not match uncompressed size");
	}
	if (payload.size() != info.payloadSize) {
		PkgFail(PkgError::Corrupt, "payload size does not match stored size");
	}
	if (info.payloadSize == 0) {
		// Sparse block: no stored bytes and no split to parse.
		std::fill(dst.begin(), dst.end(), uint8_t{0});
		return;
	}

	const StoredChunkSplit split = ParseStoredChunkSplit(info);
	DecodeOneChunk(info, payload.first(split.comp0), split.uncomp0, 0, split.flags0, dst);
	if (split.split) {
		DecodeOneChunk(info, payload.subspan(split.comp0), split.uncomp1, split.uncomp0,
		               split.flags1, dst);
	}
}

} // namespace Common::Pkg::Kraken
