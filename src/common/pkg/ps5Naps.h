#ifndef KYTY_COMMON_PKG_PS5_NAPS_H_
#define KYTY_COMMON_PKG_PS5_NAPS_H_

// NAPS inner-image layout (naps_pkg_layout.dat) of a finalized PS5 package.
// It maps the logical offsets of pfs_image.dat to its stored (raw or
// Kraken-compressed) bytes.
//
// Adapted from SharpEmu src/SharpEmu.HLE/FileSystem/Pkg/Ps5Naps.cs
// (GPL-2.0-only, Copyright (C) 2026 SharpEmu Emulator Project) at commit
// 99cfff94 (the companion PS5 package ports use 488cbd11). Attribution
// preserved; C++ is original to KytyPS5.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace Common::Pkg {

class Ps5Naps;

struct NapsCounts {
	uint32_t numFiles = 0;
	uint8_t compressionType = 0;
	uint32_t numKeys = 0;
	uint32_t numShuffle = 0;
	uint32_t numUblocks = 0;
	uint32_t numOuterBlocks = 0;
	uint32_t numCblockInfo = 0;

	[[nodiscard]] int64_t NumU2c() const {
		return (static_cast<int64_t>(numUblocks) + 8) >> 3;
	}
};

// A logical boundary in the inner image. `kind == KindMount` with the last such
// entry gives the image's logical size; other kinds mark file boundaries.
struct NapsFileOffset {
	uint8_t kind = 0;
	uint64_t uncompressedOffset = 0;
};

struct NapsCblock {
	bool isRunBase = false;
	uint32_t coffsetMod = 0;
	uint32_t clenEvenMinus1 = 0;
	uint8_t kdePredictor = 0;
	uint8_t shuffleIdx = 0;
	uint32_t coffsetStart256K = 0;

	// Compressed length of the first Kraken chunk of a block.
	[[nodiscard]] uint32_t EvenComp() const { return clenEvenMinus1 + 1; }
	[[nodiscard]] bool IsKraken() const { return (kdePredictor & 2) != 0; }
	[[nodiscard]] uint32_t KrakenFlags() const {
		return static_cast<uint32_t>(kdePredictor) |
		       (static_cast<uint32_t>(shuffleIdx) << 4);
	}

	// A run base holds twice the 256 KiB block index; the following data record
	// supplies the byte offset within that block.
	[[nodiscard]] int64_t RunOnDisk(const NapsCblock& first) const;
};

// A CblockInfo placement that passed the structural checks. Only a walk over
// all blocks can tell two such placements apart.
struct NapsCandidate {
	int64_t start = 0;
	std::vector<NapsCblock> cblocks;
};

class Ps5Naps {
public:
	static constexpr int64_t UblockSize = 0x40000;
	// The header counts pfs_image.dat in 64 KiB outer blocks.
	static constexpr int64_t OuterBlockSize = 0x10000;
	static constexpr uint8_t KindMount = 0x40;

	static Ps5Naps Parse(const std::vector<uint8_t>& blob);
	static NapsCounts DecodeHeader(const std::vector<uint8_t>& blob);
	// `at` must be the start of a 9-byte record in `blob`.
	static NapsCblock DecodeCblock(const std::vector<uint8_t>& blob, size_t at);

	// The logical size of the inner image, from the last mount-kind entry.
	[[nodiscard]] int64_t MountSize() const;
	// The first file boundary after `current`, or `mount` when there is none.
	[[nodiscard]] int64_t NextBoundary(int64_t current, int64_t mount) const;
	// The first entry at or after `offset`, in table order among equal offsets.
	[[nodiscard]] std::optional<NapsFileOffset> FirstAtOrAfter(int64_t offset) const;

	[[nodiscard]] const NapsCounts& Counts() const noexcept { return m_counts; }
	[[nodiscard]] const std::vector<NapsFileOffset>& FileOffsets() const noexcept {
		return m_fileOffsets;
	}
	[[nodiscard]] const std::vector<NapsCandidate>& Candidates() const noexcept {
		return m_candidates;
	}

private:
	Ps5Naps(NapsCounts counts, std::vector<NapsFileOffset> fileOffsets,
	        std::vector<NapsCandidate> candidates);

	static std::vector<NapsCblock> ReadCblocks(const std::vector<uint8_t>& blob, int64_t start,
	                                           uint32_t count, int64_t imageSize);

	NapsCounts m_counts;
	std::vector<NapsFileOffset> m_fileOffsets;
	std::vector<NapsCandidate> m_candidates;
};

} // namespace Common::Pkg

#endif /* KYTY_COMMON_PKG_PS5_NAPS_H_ */
