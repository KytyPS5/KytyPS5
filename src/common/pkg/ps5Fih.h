#ifndef KYTY_COMMON_PKG_PS5_FIH_H_
#define KYTY_COMMON_PKG_PS5_FIH_H_

// PS5 finalized image header (FIH, "\x7FFIH", little-endian).
//
// Adapted from SharpEmu src/SharpEmu.HLE/FileSystem/Pkg/Ps5Fih.cs
// (GPL-2.0-only, Copyright (C) 2026 SharpEmu Emulator Project).
// Layout follows the pkg-to-anyps5 reader. Attribution preserved; C++ is original.

#include <cstdint>

namespace Common::Pkg {

class PackageSource;

struct Ps5Fih {
	static constexpr int HeaderSize = 0x100;

	uint16_t formatVersion = 0;
	int64_t pfsOffset = -1;
	int64_t pfsSize = -1;
	int64_t superblockOffset = -1;
	int64_t cntOffset = -1;

	static Ps5Fih Read(const PackageSource& source);
};

} // namespace Common::Pkg

#endif /* KYTY_COMMON_PKG_PS5_FIH_H_ */
