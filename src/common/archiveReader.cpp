#include "common/archiveReader.h"

#include <atomic>
#include <mutex>
#include <string>
#include <utility>

namespace Common {

class ArchiveReader::ErrorState {
public:
	[[nodiscard]] bool HasError() const {
		std::lock_guard lock(m_mutex);
		return m_failed;
	}

	[[nodiscard]] std::string LastError() const {
		std::lock_guard lock(m_mutex);
		return m_message;
	}

	void SetError(std::string message) {
		std::lock_guard lock(m_mutex);
		m_message = std::move(message);
		m_failed = true;
	}

	void ClearError() {
		std::lock_guard lock(m_mutex);
		m_failed = false;
		m_message.clear();
	}

private:
	mutable std::mutex m_mutex;
	bool m_failed = false;
	std::string m_message;
};

ArchiveReader::ArchiveReader(): m_error(std::make_shared<ErrorState>()) {}

bool ArchiveReader::HasError() const {
	return m_error && m_error->HasError();
}

std::string ArchiveReader::LastError() const {
	return m_error ? m_error->LastError() : std::string {};
}

void ArchiveReader::SetError(std::string message) {
	if (!m_error) {
		m_error = std::make_shared<ErrorState>();
	}
	m_error->SetError(std::move(message));
}

void ArchiveReader::ClearError() {
	if (m_error) {
		m_error->ClearError();
	}
}

} // namespace Common
