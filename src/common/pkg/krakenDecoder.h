#ifndef KYTY_COMMON_PKG_KRAKEN_DECODER_H_
#define KYTY_COMMON_PKG_KRAKEN_DECODER_H_

// Dispatch for PS5 inner-image blocks.
//
// Format notes: docs/pkg-kraken-format.md.
// Provenance, references and license boundary: src/common/pkg/krakenProvenance.md.
//
// Stored and sparse blocks are handled verbatim / zero-filled. A Kraken block
// is decoded by the verified general single-chunk path in
// kraken/fullBlockGeneral.* behind strict variant gates. All framing facts
// are derived from the payload header and the NAPS geometry: no expected
// output byte, code-length table or oracle value is embedded here, and no
// GPL-3.0 implementation was read or copied.

#include "common/pkg/kraken/chunkFrame.h"
#include "common/pkg/kraken/fullBlockGeneral.h"
#include "common/pkg/packageError.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>

namespace Common::Pkg {

enum class InnerBlockKind : uint8_t {
	Stored,  // Verbatim bytes; stored size equals uncompressed size.
	Sparse,  // No stored bytes; destination is zero-filled.
	Kraken,  // Header-stripped newLZ block, decoded by the general path.
};

// Geometry from one NAPS CblockInfo record plus the file-offset table.
// The dispatcher only needs the kind and the two sizes; the other fields are
// retained so the decoder can consume them without changing callers.
struct InnerBlockInfo {
	InnerBlockKind kind = InnerBlockKind::Stored;
	uint64_t storedOffset = 0;    // On-disk offset in pfs_image.dat.
	uint32_t storedSize = 0;      // Number of stored bytes.
	uint32_t uncompressedSize = 0; // Logical size of the 256 KiB block.
	uint32_t flags = 0;           // NAPS kde_predictor | (shuffle_idx << 4).
	uint32_t evenComp = 0;        // Compressed length of the first 128 KiB chunk.
};

namespace KrakenDispatch {

// The verified general path consumes ONE seeded chunk. A seeded chunk starts
// with the 8-byte literal seed, one control byte, then the Lit array. The only
// accepted Lit header is the long form (bit 7 clear) of type 2 (bits 4..6).
// These widths are format facts from docs/pkg-kraken-format.md; the actual
// Huffman source size and literal count are read from the header bytes below,
// never supplied by a caller as a guessed or observed constant.
inline constexpr size_t kSeedSize = Kraken::kChunkFrameSeedSize;
inline constexpr size_t kControlSize = 1;
inline constexpr size_t kLitHeaderSize = 5;
inline constexpr size_t kHuffBegin = kSeedSize + kControlSize + kLitHeaderSize;

[[noreturn]] inline void FailUnsupported(std::string_view why,
                                         std::string_view context) {
	std::string message = "Kraken variant is not decoded (" + std::string(why);
	if (!context.empty()) {
		message += "; ";
		message += context;
	}
	message += ")";
	PkgFail(PkgError::UnsupportedCompression, message);
}

// Decode one seeded, single-chunk Kraken payload into `dst` using only the
// general decoder. Returns normally on success. On any unverified variant or
// corrupt input a PkgException propagates (UnsupportedCompression for a
// variant we refuse, Corrupt for inconsistent caller geometry); `dst` is
// never filled with zeros or partial output on failure.
//
// `context` is purely diagnostic (e.g. NAPS block position); it never feeds
// the decoder. The general decoder performs the remaining gates itself:
// single-chunk framing, zero excess, old-form code lengths, canonical LUT,
// stored Cmd/Offs/Len, sufficient trailing window, no 0xFF/long-form escapes
// and an exact output size. A Pending result from any of those stages is
// surfaced as UnsupportedCompression with its stage and bit position.
inline void DecodeKrakenBlock(std::span<const uint8_t> payload, uint32_t uncomp,
                              uint32_t evenComp, uint32_t flags,
                              std::span<uint8_t> dst,
                              std::string_view context = {}) {
	// A block is one or two 128 KiB chunks. Two-chunk blocks (shared or
	// restarted window) go through the general path; larger sizes are outside
	// the verified format and reported as Unsupported.
	if (uncomp > 2u * Kraken::kChunkFrameMaxOutput) {
		FailUnsupported("uncompressed size exceeds the two-chunk gate (262144 bytes)",
		                context);
	}
	// Genuinely inconsistent caller geometry is Corrupt, not a variant gate.
	if (uncomp == 0 || dst.size() != uncomp || payload.empty()) {
		PkgFail(PkgError::Corrupt, "Kraken block has inconsistent geometry");
	}

	// The general decoder derives every array header (stored or Huffman), the
	// post-control array start (including an excess continuation byte) and the
	// two-chunk split entirely from the bitstream.  The old caller-side Lit probe
	// read byte 9 unconditionally, which is raw data when the first chunk is a
	// stored verbatim copy; it is intentionally gone.  Zeros mean "derive it".
	const size_t codeLengthStartBit = 0;
	const size_t huffSrcEnd = 0;
	const size_t litCount = 0;

	// Empty oracle: comparison numbers are disabled, so every decoded value
	// comes from the bitstream and no expected byte can repair a parse.
	const Kraken::GeneralOracle oracle;
	const Kraken::GeneralFullResult result = Kraken::DecodeFullBlockGeneral(
	    payload, uncomp, evenComp, static_cast<uint8_t>(flags),
	    codeLengthStartBit, huffSrcEnd, litCount, oracle);
	if (result.status != Kraken::GeneralFullResult::Status::Ok) {
		FailUnsupported("stage=" + result.stage + ", bit=" +
		                    std::to_string(result.bitPos) + ": " + result.detail,
		                context);
	}
	if (result.output.size() != dst.size()) {
		PkgFail(PkgError::Corrupt, "Kraken general decode produced the wrong output size");
	}
	std::copy(result.output.begin(), result.output.end(), dst.begin());
}

} // namespace KrakenDispatch

// Copies or zeroes one logical block. `payload` is the stored slice of
// pfs_image.dat; `dst` has exactly `info.uncompressedSize` bytes.
//
// Throws PkgException(Corrupt) for inconsistent geometry and
// PkgException(UnsupportedCompression) for an unverified Kraken variant.
inline void DecodeInnerBlock(const InnerBlockInfo& info,
                             std::span<const uint8_t> payload,
                             std::span<uint8_t> dst) {
	if (dst.size() != info.uncompressedSize) {
		PkgFail(PkgError::Corrupt, "inner block destination size mismatch");
	}

	switch (info.kind) {
	case InnerBlockKind::Stored:
		if (payload.size() != info.storedSize || payload.size() != dst.size()) {
			PkgFail(PkgError::Corrupt, "stored inner block size mismatch");
		}
		if (!payload.empty()) {
			std::memcpy(dst.data(), payload.data(), payload.size());
		}
		return;
	case InnerBlockKind::Sparse:
		if (!payload.empty() || info.storedSize != 0) {
			PkgFail(PkgError::Corrupt, "sparse inner block has stored bytes");
		}
		std::fill(dst.begin(), dst.end(), uint8_t{0});
		return;
	case InnerBlockKind::Kraken:
		if (payload.size() != info.storedSize) {
			PkgFail(PkgError::Corrupt, "Kraken inner block size mismatch");
		}
		KrakenDispatch::DecodeKrakenBlock(payload, info.uncompressedSize,
		                                  info.evenComp, info.flags, dst);
		return;
	}
	PkgFail(PkgError::BadType, "unknown inner block kind");
}

} // namespace Common::Pkg

#endif /* KYTY_COMMON_PKG_KRAKEN_DECODER_H_ */
