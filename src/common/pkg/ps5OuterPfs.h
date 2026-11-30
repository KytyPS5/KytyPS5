#ifndef KYTY_COMMON_PKG_PS5_OUTER_PFS_H_
#define KYTY_COMMON_PKG_PS5_OUTER_PFS_H_

// Outer PFS of a finalized PS5 image (holds pfs_image.dat + naps_pkg_layout.dat).
//
// Adapted from SharpEmu src/SharpEmu.HLE/FileSystem/Pkg/Ps5OuterPfs.cs
// (GPL-2.0-only, Copyright (C) 2026 SharpEmu Emulator Project).
// Attribution preserved; C++ is original.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Common::Pkg {

class PackageSource;

struct Ps5PfsSuperblock {
	static constexpr uint64_t PfsMagic = 20130315; // 0x01332A0B
	uint16_t mode = 0;
	int64_t blockSize = 0;
	int64_t inodeCount = 0;
	int64_t inodeBlockCount = 0;
	int64_t inodeTableBlock = 0;
	std::vector<uint8_t> seed; // 16 bytes

	static Ps5PfsSuperblock Parse(const std::vector<uint8_t>& buf);
};

struct Ps5InodeLayout {
	int size = 0;
	int firstPointer = 0;
	int stride = 0;
	int pointerAt = 0;
	bool pointer64 = false;

	int64_t Pointer(const std::vector<uint8_t>& buf, int index) const;
};

struct Ps5Inode {
	int64_t size = 0;
	std::vector<int64_t> direct;   // 12 entries
	std::vector<int64_t> indirect; // 5 levels
};

// A file of the outer PFS, read through its block list.
class Ps5OuterFile {
public:
	Ps5OuterFile(std::shared_ptr<PackageSource> source, int64_t baseOffset, int64_t blockSize,
	             std::vector<int64_t> blocks, int64_t size);

	[[nodiscard]] int64_t Size() const { return m_size; }
	void ReadExactAt(void* data, uint64_t size, int64_t offset) const;
	std::vector<uint8_t> ReadAll() const;
	// Package offset just past the last byte read; 0 for empty range.
	int64_t SourceEnd(int64_t offset, int64_t count) const;

private:
	std::shared_ptr<PackageSource> m_source;
	int64_t m_baseOffset = 0;
	int64_t m_blockSize = 0;
	std::vector<int64_t> m_blocks;
	int64_t m_size = 0;
};

struct Ps5Dirent {
	uint32_t inode = 0;
	uint32_t kind = 0;
	std::vector<uint8_t> name;

	[[nodiscard]] bool IsSelfOrParentDirectory() const;
	static std::vector<Ps5Dirent> Parse(const std::vector<uint8_t>& buffer, int64_t blockSize);
};

class Ps5OuterPfs {
public:
	static std::unique_ptr<Ps5OuterPfs> Open(std::shared_ptr<PackageSource> source,
	                                          int64_t pfsOffset, int64_t pfsSize,
	                                          int64_t superblockOffset);

	[[nodiscard]] const Ps5PfsSuperblock& Superblock() const { return m_superblock; }
	[[nodiscard]] int64_t InodeCount() const { return static_cast<int64_t>(m_inodes.size()); }
	Ps5OuterFile OpenFile(uint32_t inode) const;
	// Finds a regular file by name anywhere in the outer tree.
	std::optional<uint32_t> Find(const std::string& name) const;

	static int64_t BlockOffset(int64_t baseOffset, int64_t block, int64_t blockSize);

private:
	Ps5OuterPfs(std::shared_ptr<PackageSource> source, int64_t base, int64_t size,
	            Ps5PfsSuperblock superblock, Ps5InodeLayout layout, std::vector<Ps5Inode> inodes);

	std::shared_ptr<PackageSource> m_source;
	int64_t m_base = 0;
	int64_t m_size = 0;
	Ps5PfsSuperblock m_superblock;
	Ps5InodeLayout m_layout;
	std::vector<Ps5Inode> m_inodes;
};

} // namespace Common::Pkg

#endif /* KYTY_COMMON_PKG_PS5_OUTER_PFS_H_ */
