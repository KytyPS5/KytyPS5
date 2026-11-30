#include "common/pkg/kraken/entropyArray.h"

namespace Common::Pkg::Kraken {

size_t DecodeEntropyArray(std::span<const uint8_t> input, size_t want,
                          std::vector<uint8_t>& out) {
	if (input.empty()) {
		PkgFail(PkgError::Corrupt, "entropy array is empty");
	}
	uint8_t first = input[0];
	EntropyType type = static_cast<EntropyType>((first >> 4) & 0x7);
	if (type == EntropyType::Stored) {
		// Short form: high bit set, 12-bit source length in first two bytes.
		// Long form: 3-byte header with 18-bit length. Both verbatim.
		size_t header = 0;
		size_t length = 0;
		if (first & 0x80) {
			if (input.size() < 2) {
				PkgFail(PkgError::Corrupt, "stored entropy array truncated");
			}
			length = (static_cast<size_t>(first & 0x0F) << 8) | input[1];
			header = 2;
		} else {
			if (input.size() < 3) {
				PkgFail(PkgError::Corrupt, "stored entropy array truncated");
			}
			length = (static_cast<size_t>(input[0]) << 16) |
			         (static_cast<size_t>(input[1]) << 8) | input[2];
			length &= 0x3FFFF;
			header = 3;
		}
		if (input.size() < header + length) {
			PkgFail(PkgError::Corrupt, "stored entropy array overruns input");
		}
		if (length != want) {
			PkgFail(PkgError::Corrupt, "stored entropy array size mismatch");
		}
		out.insert(out.end(), input.begin() + header, input.begin() + header + length);
		return header + length;
	}
	if (type == EntropyType::Huffman2 || type == EntropyType::Huffman4) {
		// Phase 1: validate that a Huffman header is present and bounded, then
		// defer the code-length table + payload to phase 2.
		if (input.size() < 3) {
			PkgFail(PkgError::Corrupt, "huffman entropy array truncated");
		}
		PkgFail(PkgError::UnsupportedCompression, "huffman entropy arrays are not yet decoded");
	}
	PkgFail(PkgError::UnsupportedCompression, "unsupported entropy array type");
}

} // namespace Common::Pkg::Kraken
