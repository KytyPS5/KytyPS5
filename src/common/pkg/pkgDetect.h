#ifndef KYTY_COMMON_PKG_PKG_DETECT_H_
#define KYTY_COMMON_PKG_PKG_DETECT_H_

// Package magic detection (extension + 4-byte probe).
//
// SharpEmu GamePackage::Open behavior (GPL-2.0-only) adapted to KytyPS5:
// PS4 "\x7FCNT" is recognized but refused for direct mount; PS5 "\x7FFIH"
// proceeds to FIH validation. Attribution preserved; C++ is original.

#include <filesystem>

namespace Common::Pkg {

enum class PkgKind {
	Unknown,
	Ps4,
	Ps5,
};

[[nodiscard]] bool HasPkgExtension(const std::filesystem::path& path);
[[nodiscard]] PkgKind ProbePkgKind(const std::filesystem::path& path);
[[nodiscard]] bool IsPs5PkgPath(const std::filesystem::path& path);

} // namespace Common::Pkg

#endif /* KYTY_COMMON_PKG_PKG_DETECT_H_ */
