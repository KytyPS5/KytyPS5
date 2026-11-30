#ifndef KYTY_COMMON_PKG_PS5_INNER_IMAGE_H_
#define KYTY_COMMON_PKG_PS5_INNER_IMAGE_H_

// Inner PFS of a finalized PS5 package (pfs_image.dat), mapped by NAPS.
//
// Adapted from SharpEmu src/SharpEmu.HLE/FileSystem/Pkg/Ps5InnerImage.cs
// (GPL-2.0-only, Copyright (C) 2026 SharpEmu Emulator Project) at commit
// 99cfff94 (the companion PS5 package ports use 488cbd11). Attribution
// preserved; C++ is original to KytyPS5.
//
// Stored, sparse and Kraken blocks are all served here. Kraken payloads are
// decoded on demand by the native decoder in kraken/fullBlockGeneral.* (through
// pkg/krakenDecoder.h); no game file is ever materialized on disk.

#include "common/pkg/ps5Naps.h"
#include "common/pkg/ps5OuterPfs.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace Common::Pkg {

// A regular file of the inner image: path components below uroot, logical byte
// offset and size.
struct Ps5InnerFile {
	std::vector<std::string> components;
	int64_t logical = 0;
	int64_t size = 0;

	[[nodiscard]] std::string Path() const;
};

class Ps5InnerImage {
	static constexpr size_t InvalidBlock = static_cast<size_t>(-1);

public:
	struct UBlock {
		int64_t logical = 0;
		int64_t onDisk = 0;
		uint32_t compressed = 0;
		uint32_t uncompressed = 0;
		bool kraken = false;
		uint32_t evenComp = 0;
		uint32_t flags = 0;
	};

	using SpanAction = std::function<void(const uint8_t*, size_t)>;

	static std::unique_ptr<Ps5InnerImage> Open(const Ps5OuterFile& image,
	                                           const std::vector<uint8_t>& napsBlob);

	Ps5InnerImage(const Ps5InnerImage&) = delete;
	Ps5InnerImage& operator=(const Ps5InnerImage&) = delete;

	[[nodiscard]] int64_t Mount() const noexcept { return m_mount; }

	// Lists the regular files under uroot with validated, safe names.
	std::vector<Ps5InnerFile> ListFiles();

	void ReadAt(int64_t logical, std::span<uint8_t> buffer);
	[[nodiscard]] std::vector<uint8_t> ReadBytes(int64_t logical, size_t size);
	// Streams logical bytes to `sink` one block at a time.
	void CopyTo(int64_t logical, int64_t size, const SpanAction& sink);

	// Package offset just past the last byte that decoding [logical, logical+size)
	// reads: every overlapping stored block loads its whole payload.
	[[nodiscard]] int64_t SourceEnd(int64_t logical, int64_t size) const;

	[[nodiscard]] size_t BlockCount() const noexcept { return m_blocks.size(); }
	[[nodiscard]] const UBlock& GetBlock(size_t index) const;
	[[nodiscard]] size_t FindBlock(int64_t logical) const;

	// Decode state of one thread: the last decoded block and its stored payload.
	class BlockReader {
	public:
		explicit BlockReader(Ps5InnerImage& owner) noexcept : m_owner(owner) {}

		void CopyTo(int64_t logical, int64_t size, const SpanAction& sink);
		void DecodeBlock(size_t index, std::span<uint8_t> destination);

	private:
		void LoadBlock(size_t index);

		Ps5InnerImage& m_owner;
		size_t m_cachedIndex = InvalidBlock;
		std::vector<uint8_t> m_decoded;
		std::vector<uint8_t> m_payload;
	};

	// A separate reader lets parallel extraction decode the same image.
	[[nodiscard]] BlockReader CreateReader() noexcept { return BlockReader(*this); }

private:
	Ps5InnerImage(Ps5OuterFile image, std::vector<UBlock> blocks,
	              std::vector<uint64_t> boundaries, int64_t mount);

	struct InnerInode {
		uint16_t mode = 0;
		int64_t size = 0;
		int64_t logical = 0;

		[[nodiscard]] bool IsDirectory() const noexcept { return (mode & 0xF000) == 0x4000; }
	};

	class Tree {
	public:
		// `tail` must outlive the Tree; callers keep it in the same scope.
		Tree(const std::vector<uint8_t>& tail, int64_t tailBase, int blockSize,
		     std::vector<InnerInode> inodes);

		static Tree Parse(const std::vector<uint8_t>& tail, int64_t superblockOffset,
		                  int64_t tailBase);

		[[nodiscard]] int BlockSize() const noexcept { return m_blockSize; }
		[[nodiscard]] const std::vector<InnerInode>& Inodes() const noexcept { return m_inodes; }
		// The bytes of [logical, logical+size) when they sit inside the decoded tail.
		[[nodiscard]] std::optional<std::vector<uint8_t>> Local(int64_t logical, int64_t size) const;

	private:
		const std::vector<uint8_t>* m_tail;
		int64_t m_tailBase;
		int m_blockSize;
		std::vector<InnerInode> m_inodes;
	};

	static std::vector<UBlock> WalkBlocks(const Ps5Naps& layout,
	                                      const std::vector<NapsCblock>& records, int64_t mount);
	static void AppendSparse(const Ps5Naps& layout, int64_t mount, int64_t& uncompressed,
	                         std::vector<UBlock>& output);
	static std::optional<int64_t> FindSuperblock(const std::vector<uint8_t>& buffer, int64_t mount);
	void WalkDir(const Tree& tree, uint32_t inode, const std::vector<std::string>& path,
	             bool underUroot, std::vector<Ps5InnerFile>& files,
	             std::vector<char>& seen, int depth);

	Ps5OuterFile m_image;
	std::vector<UBlock> m_blocks;
	std::vector<uint64_t> m_boundaries;
	int64_t m_mount = 0;
	BlockReader m_defaultReader;
};

} // namespace Common::Pkg

#endif /* KYTY_COMMON_PKG_PS5_INNER_IMAGE_H_ */
