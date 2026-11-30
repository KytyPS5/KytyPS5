#include "common/common.h"
#include "common/pkg/packageSource.h"

#include <cerrno>
#include <cstring>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
namespace Common::Pkg {
struct PackageSource::WinHandle {
	HANDLE handle = INVALID_HANDLE_VALUE;
};
} // namespace Common::Pkg
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace Common::Pkg {

namespace {

void FailIo(const std::filesystem::path& path, const char* what) {
	std::string message = "PKG I/O failure in ";
	message += what;
	message += ": ";
	message += path.string();
	throw PkgException(PkgError::Io, message);
}

} // namespace

std::unique_ptr<PackageSource> PackageSource::Open(const std::filesystem::path& path,
                                                    std::string* error) {
	auto source = std::unique_ptr<PackageSource>(new PackageSource(path));
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	(void)error;
	HANDLE handle =
	    CreateFileW(path.c_str(), GENERIC_READ,
	                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
	                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
	if (handle == INVALID_HANDLE_VALUE) {
		throw PkgException(PkgError::NotFound, "PKG file not found");
	}
	LARGE_INTEGER size {};
	if (!GetFileSizeEx(handle, &size) || size.QuadPart < 0) {
		CloseHandle(handle);
		throw PkgException(PkgError::Io, "PKG file size query failed");
	}
	source->m_handle = std::make_unique<WinHandle>();
	source->m_handle->handle = handle;
	source->m_length = static_cast<int64_t>(size.QuadPart);
#else
	int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0) {
		if (errno == ENOENT) {
			if (error != nullptr) {
				*error = "PKG file not found: " + path.string();
			}
			throw PkgException(PkgError::NotFound, "PKG file not found");
		}
		FailIo(path, "open");
	}
	struct stat st {};
	if (::fstat(fd, &st) != 0) {
		::close(fd);
		FailIo(path, "fstat");
	}
	source->m_fd = fd;
	source->m_length = static_cast<int64_t>(st.st_size);
	if (source->m_length < 0) {
		source->m_length = 0;
	}
#endif
	return source;
}

PackageSource::PackageSource(std::filesystem::path path): m_path(std::move(path)) {}

PackageSource::~PackageSource() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	if (m_handle && m_handle->handle != INVALID_HANDLE_VALUE) {
		CloseHandle(m_handle->handle);
	}
#else
	if (m_fd >= 0) {
		::close(m_fd);
	}
#endif
}

void PackageSource::CheckedRange(int64_t offset, uint64_t size, int64_t length) {
	if (offset < 0 || offset > length || size > static_cast<uint64_t>(length - offset)) {
		throw PkgException(PkgError::Corrupt, "PKG read is past the end of the package.");
	}
}

void PackageSource::ReadExactAt(void* data, uint64_t size, int64_t offset) const {
	CheckedRange(offset, size, m_length);
	uint8_t* out = static_cast<uint8_t*>(data);
	uint64_t done = 0;
	while (done < size) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		OVERLAPPED overlapped {};
		uint64_t position = static_cast<uint64_t>(offset) + done;
		overlapped.Offset = static_cast<DWORD>(position & 0xFFFFFFFFu);
		overlapped.OffsetHigh = static_cast<DWORD>((position >> 32) & 0xFFFFFFFFu);
		DWORD got = 0;
		BOOL ok = ReadFile(m_handle->handle, out + done, static_cast<DWORD>(size - done), &got,
		                   &overlapped);
		if (!ok) {
			DWORD err = GetLastError();
			if (err == ERROR_HANDLE_EOF) {
				break;
			}
			throw PkgException(PkgError::Io, "PKG overlapped read failed.");
		}
		if (got == 0) {
			break;
		}
		done += got;
#else
		ssize_t got = ::pread(m_fd, out + done, size - done,
		                      static_cast<off_t>(offset + static_cast<int64_t>(done)));
		if (got < 0) {
			if (errno == EINTR) {
				continue;
			}
			throw PkgException(PkgError::Io, std::string("PKG pread failed: ") +
			                                      std::strerror(errno));
		}
		if (got == 0) {
			break;
		}
		done += static_cast<uint64_t>(got);
#endif
	}
	if (done != size) {
		throw PkgException(PkgError::Corrupt, "PKG file ended unexpectedly during exact read.");
	}
}

uint64_t PackageSource::ReadAt(void* data, uint64_t size, int64_t offset) const {
	if (offset < 0) {
		throw PkgException(PkgError::Corrupt, "PKG read at negative offset.");
	}
	if (offset >= m_length || size == 0) {
		return 0;
	}
	uint64_t count = size;
	if (count > static_cast<uint64_t>(m_length - offset)) {
		count = static_cast<uint64_t>(m_length - offset);
	}
	ReadExactAt(data, count, offset);
	return count;
}

std::vector<uint8_t> PackageSource::ReadBytes(int64_t offset, uint64_t size) const {
	CheckedRange(offset, size, m_length);
	std::vector<uint8_t> bytes(static_cast<size_t>(size));
	if (!bytes.empty()) {
		ReadExactAt(bytes.data(), size, offset);
	}
	return bytes;
}

uint8_t PackageSource::ReadU8(int64_t offset) const {
	uint8_t value = 0;
	ReadExactAt(&value, 1, offset);
	return value;
}

uint16_t PackageSource::ReadU16LE(int64_t offset) const {
	uint8_t buf[2] = {};
	ReadExactAt(buf, 2, offset);
	return static_cast<uint16_t>(buf[0] | (static_cast<uint16_t>(buf[1]) << 8));
}

uint16_t PackageSource::ReadU16BE(int64_t offset) const {
	uint8_t buf[2] = {};
	ReadExactAt(buf, 2, offset);
	return static_cast<uint16_t>((static_cast<uint16_t>(buf[0]) << 8) | buf[1]);
}

uint32_t PackageSource::ReadU32LE(int64_t offset) const {
	uint8_t buf[4] = {};
	ReadExactAt(buf, 4, offset);
	return static_cast<uint32_t>(buf[0]) | (static_cast<uint32_t>(buf[1]) << 8) |
	       (static_cast<uint32_t>(buf[2]) << 16) | (static_cast<uint32_t>(buf[3]) << 24);
}

uint32_t PackageSource::ReadU32BE(int64_t offset) const {
	uint8_t buf[4] = {};
	ReadExactAt(buf, 4, offset);
	return (static_cast<uint32_t>(buf[0]) << 24) | (static_cast<uint32_t>(buf[1]) << 16) |
	       (static_cast<uint32_t>(buf[2]) << 8) | static_cast<uint32_t>(buf[3]);
}

uint64_t PackageSource::ReadU64LE(int64_t offset) const {
	uint8_t buf[8] = {};
	ReadExactAt(buf, 8, offset);
	uint64_t value = 0;
	for (int i = 7; i >= 0; --i) {
		value = (value << 8) | buf[i];
	}
	return value;
}

uint64_t PackageSource::ReadU64BE(int64_t offset) const {
	uint8_t buf[8] = {};
	ReadExactAt(buf, 8, offset);
	uint64_t value = 0;
	for (int i = 0; i < 8; ++i) {
		value = (value << 8) | buf[i];
	}
	return value;
}

} // namespace Common::Pkg
