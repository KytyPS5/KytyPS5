#include "common/pkg/kraken/huffman.h"

namespace Common::Pkg::Kraken {

bool HuffmanDecoder::Build(std::span<const uint8_t> codeLengths) {
	m_lengths.assign(codeLengths.begin(), codeLengths.end());
	m_firstCode.assign(MaxBits + 2, 0);
	m_firstSymbol.assign(MaxBits + 2, 0);
	if (m_lengths.empty()) {
		return false;
	}
	size_t count[MaxBits + 2] = {};
	for (uint8_t len : m_lengths) {
		if (len > MaxBits) {
			return false;
		}
		if (len != 0) {
			count[len] += 1;
		}
	}
	uint32_t code = 0;
	size_t total = 0;
	for (size_t bits = 1; bits <= MaxBits; ++bits) {
		code = (code + static_cast<uint32_t>(count[bits - 1])) << 1;
		m_firstCode[bits] = code;
		// Symbol order: first symbol with this length in alphabet order.
		uint32_t first = 0;
		bool found = false;
		for (size_t sym = 0; sym < m_lengths.size(); ++sym) {
			if (m_lengths[sym] == bits) {
				first = static_cast<uint32_t>(sym);
				found = true;
				break;
			}
		}
		(void)found;
		m_firstSymbol[bits] = first;
		total += count[bits];
		if (code + static_cast<uint32_t>(count[bits]) > (uint32_t {1} << bits)) {
			return false; // over-subscribed
		}
	}
	if (total == 0) {
		return false;
	}
	// Single-symbol alphabet: code length must be 1 with code 0.
	if (total == 1) {
		for (size_t sym = 0; sym < m_lengths.size(); ++sym) {
			if (m_lengths[sym] != 0 && m_lengths[sym] != 1) {
				return false;
			}
		}
	}
	// Canonical codes are assigned in symbol order; decoder below walks lengths
	// comparing the buffered code, which is O(bits) per symbol and bounds-safe.
	// A fast LUT is a later optimization, not needed for correctness.
	m_maxCode = code;
	(void)m_maxCode;
	return true;
}

bool HuffmanDecoder::Decode(ForwardBitReader& bits, std::span<uint8_t> out) {
	if (m_lengths.empty() || out.empty()) {
		return false;
	}
	// Precompute per-length base offsets (symbol rank among same-length codes).
	// For clarity over speed: O(alphabet) setup, O(bits) per symbol.
	for (size_t pos = 0; pos < out.size(); ++pos) {
		uint32_t code = 0;
		bool matched = false;
		for (size_t len = 1; len <= MaxBits; ++len) {
			uint32_t bit = 0;
			if (!bits.Take(1, bit)) {
				return false;
			}
			code = (code << 1) | (bit & 1u);
			// Count symbols of this length with code <= current.
			size_t same = 0;
			for (size_t s = 0; s < m_lengths.size(); ++s) {
				if (m_lengths[s] == len) {
					same += 1;
				}
			}
			if (same == 0) {
				continue;
			}
			uint32_t first = m_firstCode[len];
			if (code < first || code >= first + same) {
				continue;
			}
			// Find (code - first)-th symbol with this length.
			uint32_t rank = code - first;
			for (size_t s = 0; s < m_lengths.size(); ++s) {
				if (m_lengths[s] == len) {
					if (rank == 0) {
						out[pos] = static_cast<uint8_t>(s);
						matched = true;
						break;
					}
					rank -= 1;
				}
			}
			if (matched) {
				break;
			}
			return false;
		}
		if (!matched) {
			return false;
		}
	}
	return true;
}

} // namespace Common::Pkg::Kraken
