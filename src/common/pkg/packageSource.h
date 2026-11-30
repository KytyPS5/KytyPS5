#ifndef KYTY_COMMON_PKG_PACKAGE_SOURCE_H_
#define KYTY_COMMON_PKG_PACKAGE_SOURCE_H_

// Positional package reader with thread-safe pread semantics.
//
// Adapted from SharpEmu src/SharpEmu.HLE/FileSystem/Pkg/PackageSource.cs
// (GPL-2.0-only, Copyright (C) 2026 SharpEmu Emulator Project) at commit
// 488cbd11. Only the positional-read discipline is reused here; the consume /
// snapshot / journal logic used by PkgZarConverter is intentionally omitted:
// KytyPS5 mounts packages read-only and never truncates them.
//
// SharpEmu attribution preserved per license. All C++ is original to KytyPS5.

#include "common/common.h"
#include "common/pkg/packageError.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace Common::Pkg {

class PackageSource {
public:
	static std::unique_ptr<PackageSource> Open(const std::filesystem::path& path,
	                                           std::string* error);
	~PackageSource();

	PackageSource(const PackageSource&) = delete;
	PackageSource& operator=(const PackageSource&) = delete;

	[[nodiscard]] int64_t Length() const { return m_length; }
	[[nodiscard]] const std::filesystem::path& Path() const { return m_path; }

	// Reads exactly `size` bytes at `offset` into `data`. Throws PkgException
	// on out-of-range access or short I/O. Thread-safe: never mutates a shared
	// file cursor (uses pread / OVERLAPPED reads internally).
	void ReadExactAt(void* data, uint64_t size, int64_t offset) const;

	// Reads up to `size` bytes at `offset`; short only at end-of-package.
	// Returns bytes read. Throws on I/O failure (not on EOF).
	uint64_t ReadAt(void* data, uint64_t size, int64_t offset) const;

	std::vector<uint8_t> ReadBytes(int64_t offset, uint64_t size) const;

	uint8_t ReadU8(int64_t offset) const;
	uint16_t ReadU16LE(int64_t offset) const;
	uint16_t ReadU16BE(int64_t offset) const;
	uint32_t ReadU32LE(int64_t offset) const;
	uint32_t ReadU32BE(int64_t offset) const;
	uint64_t ReadU64LE(int64_t offset) const;
	uint64_t ReadU64BE(int64_t offset) const;

	static void CheckedRange(int64_t offset, uint64_t size, int64_t length);

private:
	explicit PackageSource(std::filesystem::path path);

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	struct WinHandle;
	std::unique_ptr<WinHandle> m_handle;
#else
	int m_fd = -1;
#endif
	std::filesystem::path m_path;
	int64_t m_length = 0;
};

} // namespace Common::Pkg

#endif /* KYTY_COMMON_PKG_PACKAGE_SOURCE_H_ */
