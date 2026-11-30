#include "common/pkg/kraken/bitReader.h"

namespace Common::Pkg::Kraken {

bool ForwardBitReader::Refill() {
	while (m_available <= 56 && m_byte < m_data.size()) {
		m_window |= static_cast<uint64_t>(m_data[m_byte++]) << m_available;
		m_available += 8;
	}
	return m_available > 0;
}

uint32_t ForwardBitReader::Peek(size_t count) const noexcept {
	if (count == 0 || count > 24) {
		return 0;
	}
	return static_cast<uint32_t>(m_window & (count == 32 ? ~uint64_t {0} : ((uint64_t {1} << count) - 1)));
}

void ForwardBitReader::Consume(size_t count) noexcept {
	if (count >= m_available) {
		m_window = 0;
		m_available = 0;
		return;
	}
	m_window >>= count;
	m_available -= count;
}

bool ForwardBitReader::Ensure(size_t count) {
	while (m_available < count) {
		size_t before = m_available;
		if (!Refill()) {
			return false;
		}
		if (m_available == before) {
			return false;
		}
	}
	return true;
}

bool ForwardBitReader::Take(size_t count, uint32_t& out) {
	if (count == 0 || count > 24 || !Ensure(count)) {
		return false;
	}
	out = Peek(count);
	Consume(count);
	return true;
}

bool BackwardBitReader::Refill() {
	while (m_available <= 56 && m_byte > 0) {
		m_byte -= 1;
		m_window |= static_cast<uint64_t>(m_data[m_byte]) << m_available;
		m_available += 8;
	}
	return m_available > 0;
}

uint32_t BackwardBitReader::Peek(size_t count) const noexcept {
	if (count == 0 || count > 24) {
		return 0;
	}
	return static_cast<uint32_t>(m_window & (count == 32 ? ~uint64_t {0} : ((uint64_t {1} << count) - 1)));
}

void BackwardBitReader::Consume(size_t count) noexcept {
	if (count >= m_available) {
		m_window = 0;
		m_available = 0;
		return;
	}
	m_window >>= count;
	m_available -= count;
}

bool BackwardBitReader::Ensure(size_t count) {
	while (m_available < count) {
		size_t before = m_available;
		if (!Refill()) {
			return false;
		}
		if (m_available == before) {
			return false;
		}
	}
	return true;
}

bool BackwardBitReader::Take(size_t count, uint32_t& out) {
	if (count == 0 || count > 24 || !Ensure(count)) {
		return false;
	}
	out = Peek(count);
	Consume(count);
	return true;
}

} // namespace Common::Pkg::Kraken
