#ifndef KYTY_COMMON_PKG_KRAKEN_ENTROPY_ARRAY_H_
#define KYTY_COMMON_PKG_KRAKEN_ENTROPY_ARRAY_H_

// Original entropy-array dispatcher (phase 1): stored/raw arrays are decoded,
// Huffman types are parsed for header bounds and then explicitly deferred,
// tANS/RLE/recursive are rejected. No code is copied from existing decoders.

#include "common/pkg/packageError.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace Common::Pkg::Kraken {

// Entropy type from bits 4..6 of the first byte (per format notes).
enum class EntropyType : uint8_t {
	Stored = 0,
	Tans = 1,
	Huffman2 = 2,
	Rle = 3,
	Huffman4 = 4,
	Recursive = 5,
};

// Parses one entropy array header at `input` and appends decoded bytes to `out`.
// `want` is the exact expected output size. Stored arrays are fully supported.
// Huffman arrays validate header bounds and then throw UnsupportedCompression
// (phase 2 work). All other types throw UnsupportedCompression. Truncation
// throws Corrupt. Returns bytes consumed from input.
size_t DecodeEntropyArray(std::span<const uint8_t> input, size_t want, std::vector<uint8_t>& out);

} // namespace Common::Pkg::Kraken

#endif /* KYTY_COMMON_PKG_KRAKEN_ENTROPY_ARRAY_H_ */
