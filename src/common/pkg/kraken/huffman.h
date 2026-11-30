#ifndef KYTY_COMMON_PKG_KRAKEN_HUFFMAN_H_
#define KYTY_COMMON_PKG_KRAKEN_HUFFMAN_H_

// Original canonical Huffman decoder (max 11-bit codes) for the independent
// Kraken track. Textbook canonical construction from explicit code lengths;
// no tables or bit-readers are copied from any existing decoder.

#include "common/pkg/kraken/bitReader.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace Common::Pkg::Kraken {

class HuffmanDecoder {
public:
	static constexpr size_t MaxBits = 11;

	// Builds decoding tables from per-symbol code lengths (0 = unused).
	// Returns false when lengths are inconsistent or exceed MaxBits.
	bool Build(std::span<const uint8_t> codeLengths);

	// Decodes exactly `out.size()` symbols into `out`. Returns false on an
	// invalid code or truncated input. At most one symbol with an empty code
	// (single-symbol alphabet) is supported for completeness.
	bool Decode(ForwardBitReader& bits, std::span<uint8_t> out);

	[[nodiscard]] size_t Alphabet() const noexcept { return m_lengths.size(); }

private:
	std::vector<uint8_t> m_lengths;
	std::vector<uint32_t> m_firstCode; // first canonical code per length
	std::vector<uint32_t> m_firstSymbol; // first symbol index per length
	uint32_t m_maxCode = 0;
};

} // namespace Common::Pkg::Kraken

#endif /* KYTY_COMMON_PKG_KRAKEN_HUFFMAN_H_ */
