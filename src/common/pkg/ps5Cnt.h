#ifndef KYTY_COMMON_PKG_PS5_CNT_H_
#define KYTY_COMMON_PKG_PS5_CNT_H_

// Embedded CNT metadata container ("\x7FCNT", big-endian).
//
// Adapted from SharpEmu src/SharpEmu.HLE/FileSystem/Pkg/Ps5Fih.cs (Ps5Cnt part,
// GPL-2.0-only, Copyright (C) 2026 SharpEmu Emulator Project).
// Attribution preserved; C++ is original.

#include <cstdint>
#include <string>
#include <vector>

namespace Common::Pkg {

class PackageSource;

struct Ps5CntFile {
	std::string name; // relative to sce_sys
	std::vector<uint8_t> bytes;
};

struct Ps5Cnt {
	std::string contentId;
	std::vector<Ps5CntFile> files; // plain entries below sce_sys
	std::vector<std::string> skippedEncrypted;
	int64_t filesSize = 0;

	static Ps5Cnt Read(const PackageSource& source, int64_t cntOffset);
	static const char* WellKnownName(uint32_t id);
};

} // namespace Common::Pkg

#endif /* KYTY_COMMON_PKG_PS5_CNT_H_ */
