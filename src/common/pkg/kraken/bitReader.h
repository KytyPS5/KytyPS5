#ifndef KYTY_COMMON_PKG_KRAKEN_BIT_READER_H_
#define KYTY_COMMON_PKG_KRAKEN_BIT_READER_H_

// Original bitstream reader for the independent Kraken research track.
// LSB-first forward reader plus a backward reader over the same window.
// Bounds-checked; out-of-range reads fail instead of wrapping.
// No code is copied from ooz, pkg-to-anyps5, PS5PCEM or LibProsperoPKG.

#include <cstddef>
#include <cstdint>
#include <span>

namespace Common::Pkg::Kraken {

class ForwardBitReader {
public:
	explicit ForwardBitReader(std::span<const uint8_t> data) noexcept : m_data(data) {}

	[[nodiscard]] bool HasBytes(size_t count) const noexcept {
		return m_byte + count <= m_data.size();
	}
	[[nodiscard]] size_t BytePos() const noexcept { return m_byte; }
	[[nodiscard]] size_t BitsBuffered() const noexcept { return m_available; }

	// Refill the bit window from the byte stream. Returns false at EOF.
	bool Refill();
	// Take up to 24 bits (caller guarantees availability via Ensure()).
	[[nodiscard]] uint32_t Peek(size_t count) const noexcept;
	void Consume(size_t count) noexcept;
	// Ensure `count` bits are buffered; false when the stream ends first.
	bool Ensure(size_t count);
	// Take `count` bits or fail.
	bool Take(size_t count, uint32_t& out);

private:
	std::span<const uint8_t> m_data;
	size_t m_byte = 0;
	uint64_t m_window = 0;
	size_t m_available = 0;
};

class BackwardBitReader {
public:
	explicit BackwardBitReader(std::span<const uint8_t> data) noexcept : m_data(data) {
		m_byte = data.size();
	}

	[[nodiscard]] size_t BytePos() const noexcept { return m_byte; }
	bool Refill();
	[[nodiscard]] uint32_t Peek(size_t count) const noexcept;
	void Consume(size_t count) noexcept;
	bool Ensure(size_t count);
	bool Take(size_t count, uint32_t& out);

private:
	std::span<const uint8_t> m_data;
	size_t m_byte = 0;
	uint64_t m_window = 0;
	size_t m_available = 0;
};

} // namespace Common::Pkg::Kraken

#endif /* KYTY_COMMON_PKG_KRAKEN_BIT_READER_H_ */
