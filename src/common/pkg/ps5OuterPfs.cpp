#include "common/pkg/ps5OuterPfs.h"

#include "common/pkg/packageError.h"
#include "common/pkg/packageSource.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <stack>

namespace Common::Pkg {

namespace {

constexpr uint16_t ModeSigned = 0x1;
constexpr uint16_t Mode64Bit = 0x2;
constexpr uint16_t ModeEncrypted = 0x4;
constexpr int DirectBlocks = 12;
constexpr int IndirectLevels = 5;
constexpr uint32_t DirentFile = 2;
constexpr uint32_t DirentDir = 3;
constexpr int64_t MaxBlockSize = 1 << 20;
constexpr int64_t MaxOuterDirSize = 8 << 20;

const std::vector<uint8_t>& PlainNoAuthSeed() {
	static const std::vector<uint8_t> seed = {'P', 'P', 'R', 'P', 'L', 'A', 'I', 'N',
	                                           '-', 'N', 'O', 'A', 'U', 'T', 'H', '!'};
	return seed;
}

uint64_t ReadU64LEBytes(const uint8_t* data) {
	uint64_t value = 0;
	for (int i = 7; i >= 0; --i) {
		value = (value << 8) | data[i];
	}
	return value;
}

uint32_t ReadU32LEBytes(const uint8_t* data) {
	return static_cast<uint32_t>(data[0]) | (static_cast<uint32_t>(data[1]) << 8) |
	       (static_cast<uint32_t>(data[2]) << 16) | (static_cast<uint32_t>(data[3]) << 24);
}

uint16_t ReadU16LEBytes(const uint8_t* data) {
	return static_cast<uint16_t>(data[0] | (static_cast<uint16_t>(data[1]) << 8));
}

int64_t ClampToLong(uint64_t value) {
	return value > static_cast<uint64_t>(INT64_MAX) ? INT64_MAX : static_cast<int64_t>(value);
}

} // namespace

Ps5PfsSuperblock Ps5PfsSuperblock::Parse(const std::vector<uint8_t>& buf) {
	if (buf.size() < 0x380) {
		PkgFail(PkgError::Corrupt, "The PFS superblock is truncated.");
	}
	uint64_t version = ReadU64LEBytes(buf.data());
	uint64_t magic = ReadU64LEBytes(buf.data() + 8);
	if (magic != PfsMagic || (version != 1 && version != 2)) {
		PkgFail(PkgError::Corrupt, "No PFS superblock (bad version or magic).");
	}
	int64_t blockSize = static_cast<int64_t>(ReadU32LEBytes(buf.data() + 0x20));
	if (blockSize == 0 || blockSize > MaxBlockSize || blockSize % 0x1000 != 0) {
		PkgFail(PkgError::Corrupt, "Unsupported PFS block size.");
	}
	Ps5PfsSuperblock sb;
	sb.mode = ReadU16LEBytes(buf.data() + 0x1C);
	sb.blockSize = blockSize;
	sb.inodeCount = ClampToLong(ReadU64LEBytes(buf.data() + 0x30));
	sb.inodeBlockCount = ClampToLong(ReadU64LEBytes(buf.data() + 0x40));
	if (sb.inodeBlockCount < 1) {
		sb.inodeBlockCount = 1;
	}
	sb.inodeTableBlock = ClampToLong(ReadU64LEBytes(buf.data() + 0xD8));
	sb.seed.assign(buf.begin() + 0x370, buf.begin() + 0x380);
	return sb;
}

int64_t Ps5InodeLayout::Pointer(const std::vector<uint8_t>& buf, int index) const {
	int64_t at = static_cast<int64_t>(index) * stride + pointerAt;
	int64_t need = pointer64 ? 8 : 4;
	if (at < 0 || at + need > static_cast<int64_t>(buf.size())) {
		PkgFail(PkgError::Corrupt, "A PFS block pointer lies outside its block.");
	}
	if (pointer64) {
		return ClampToLong(ReadU64LEBytes(buf.data() + at));
	}
	return static_cast<int64_t>(ReadU32LEBytes(buf.data() + at));
}

Ps5OuterFile::Ps5OuterFile(std::shared_ptr<PackageSource> source, int64_t baseOffset,
                           int64_t blockSize, std::vector<int64_t> blocks, int64_t size)
    : m_source(std::move(source)),
      m_baseOffset(baseOffset),
      m_blockSize(blockSize),
      m_blocks(std::move(blocks)),
      m_size(size) {}

void Ps5OuterFile::ReadExactAt(void* data, uint64_t size, int64_t offset) const {
	if (offset < 0 || offset > m_size || size > static_cast<uint64_t>(m_size - offset)) {
		PkgFail(PkgError::Corrupt, "Read is past the end of an outer file.");
	}
	uint8_t* out = static_cast<uint8_t*>(data);
	uint64_t done = 0;
	while (done < size) {
		int64_t position = offset + static_cast<int64_t>(done);
		int64_t index = position / m_blockSize;
		int64_t within = position % m_blockSize;
		if (index < 0 || index >= static_cast<int64_t>(m_blocks.size())) {
			PkgFail(PkgError::Corrupt, "Outer file block index is out of range.");
		}
		// Coalesce a run of consecutive blocks into one read.
		int64_t run = 1;
		while (index + run < static_cast<int64_t>(m_blocks.size()) &&
		       m_blocks[static_cast<size_t>(index + run)] ==
		           m_blocks[static_cast<size_t>(index)] + run) {
			++run;
		}
		int64_t available = run * m_blockSize - within;
		uint64_t count = std::min<uint64_t>(static_cast<uint64_t>(available), size - done);
		int64_t at =
		    Ps5OuterPfs::BlockOffset(m_baseOffset, m_blocks[static_cast<size_t>(index)], m_blockSize) +
		    within;
		m_source->ReadExactAt(out + done, count, at);
		done += count;
	}
}

std::vector<uint8_t> Ps5OuterFile::ReadAll() const {
	std::vector<uint8_t> bytes(static_cast<size_t>(m_size));
	if (!bytes.empty()) {
		ReadExactAt(bytes.data(), bytes.size(), 0);
	}
	return bytes;
}

int64_t Ps5OuterFile::SourceEnd(int64_t offset, int64_t count) const {
	if (count <= 0) {
		return 0;
	}
	if (offset < 0 || offset > m_size || count > m_size - offset) {
		PkgFail(PkgError::Corrupt, "Range is past the end of an outer file.");
	}
	int64_t end = 0;
	int64_t last = (offset + count - 1) / m_blockSize;
	for (int64_t index = offset / m_blockSize; index <= last; ++index) {
		int64_t within =
		    std::min(offset + count, (index + 1) * m_blockSize) - index * m_blockSize;
		end = std::max(
		    end, Ps5OuterPfs::BlockOffset(m_baseOffset, m_blocks[static_cast<size_t>(index)],
		                                  m_blockSize) +
		             within);
	}
	return end;
}

bool Ps5Dirent::IsSelfOrParentDirectory() const {
	if (!(kind == 3 || kind == 4 || kind == 5) || name.empty()) {
		return false;
	}
	if (name.size() == 1 && name[0] == '.') {
		return true;
	}
	if (name.size() == 2 && name[0] == '.' && name[1] == '.') {
		return true;
	}
	return false;
}

std::vector<Ps5Dirent> Ps5Dirent::Parse(const std::vector<uint8_t>& buffer, int64_t blockSize) {
	std::vector<Ps5Dirent> entries;
	size_t position = 0;
	while (position < buffer.size()) {
		size_t rest = buffer.size() - position;
		if (rest < 16) {
			bool allZero = true;
			for (size_t i = position; i < buffer.size(); ++i) {
				if (buffer[i] != 0) {
					allZero = false;
					break;
				}
			}
			if (allZero) {
				break;
			}
			PkgFail(PkgError::Corrupt, "Truncated PFS directory record.");
		}
		const uint8_t* record = buffer.data() + position;
		uint32_t inode = ReadU32LEBytes(record);
		uint32_t kind = ReadU32LEBytes(record + 4);
		uint32_t nameLength = ReadU32LEBytes(record + 8);
		uint32_t recordSize = ReadU32LEBytes(record + 12);
		if (inode == 0 && kind == 0 && nameLength == 0 && recordSize == 0) {
			int64_t skip = blockSize - static_cast<int64_t>(position % static_cast<size_t>(blockSize));
			if (skip <= 0) {
				skip = static_cast<int64_t>(rest);
			}
			position += static_cast<size_t>(std::min<int64_t>(skip, static_cast<int64_t>(rest)));
			continue;
		}
		if (recordSize < 16 || recordSize > 0x1000 || nameLength > recordSize - 16 ||
		    recordSize > rest) {
			PkgFail(PkgError::Corrupt, "Bad PFS directory record.");
		}
		const uint8_t* nameBytes = record + 16;
		size_t effective = nameLength;
		for (size_t i = 0; i < nameLength; ++i) {
			if (nameBytes[i] == 0) {
				effective = i;
				break;
			}
		}
		position += recordSize;
		if (effective == 0) {
			PkgFail(PkgError::Corrupt, "PFS directory record without a name.");
		}
		Ps5Dirent entry;
		entry.inode = inode;
		entry.kind = kind;
		entry.name.assign(nameBytes, nameBytes + effective);
		entries.push_back(std::move(entry));
	}
	return entries;
}

int64_t Ps5OuterPfs::BlockOffset(int64_t baseOffset, int64_t block, int64_t blockSize) {
	if (block < 0 || blockSize <= 0) {
		PkgFail(PkgError::Corrupt, "Outer PFS block pointer is out of range.");
	}
	if (block > (INT64_MAX - baseOffset) / blockSize) {
		PkgFail(PkgError::Corrupt, "Outer PFS block pointer is out of range.");
	}
	return baseOffset + block * blockSize;
}

Ps5OuterPfs::Ps5OuterPfs(std::shared_ptr<PackageSource> source, int64_t base, int64_t size,
                         Ps5PfsSuperblock superblock, Ps5InodeLayout layout,
                         std::vector<Ps5Inode> inodes)
    : m_source(std::move(source)),
      m_base(base),
      m_size(size),
      m_superblock(std::move(superblock)),
      m_layout(layout),
      m_inodes(std::move(inodes)) {}

namespace {

Ps5InodeLayout LayoutForMode(uint16_t mode) {
	bool isSigned = (mode & ModeSigned) != 0;
	bool is64 = (mode & Mode64Bit) != 0;
	if (isSigned && !is64) {
		return Ps5InodeLayout {0x2C8, 0x64, 36, 32, false};
	}
	if (isSigned && is64) {
		return Ps5InodeLayout {0x310, 0x68, 40, 32, true};
	}
	if (!isSigned && !is64) {
		return Ps5InodeLayout {0xA8, 0x64, 4, 0, false};
	}
	return Ps5InodeLayout {0x100, 0x68, 8, 0, true};
}

} // namespace

std::unique_ptr<Ps5OuterPfs> Ps5OuterPfs::Open(std::shared_ptr<PackageSource> source,
                                               int64_t pfsOffset, int64_t pfsSize,
                                               int64_t superblockOffset) {
	bool inSegment = superblockOffset >= pfsOffset &&
	                 superblockOffset <= pfsOffset + pfsSize - 0x400;
	int64_t at = inSegment ? superblockOffset : pfsOffset;
	std::vector<uint8_t> sbBytes = source->ReadBytes(at, 0x400);
	Ps5PfsSuperblock superblock = Ps5PfsSuperblock::Parse(sbBytes);
	if ((superblock.mode & ModeEncrypted) != 0) {
		const std::vector<uint8_t>& plain = PlainNoAuthSeed();
		if (superblock.seed != plain) {
			PkgFail(PkgError::Encrypted,
			         "The PS5 package's outer PFS is encrypted (its seed is not "
			         "PPRPLAIN-NOAUTH!); only fake/debug packages are supported.");
		}
	}
	if (superblock.inodeCount <= 0 || superblock.inodeCount > (1 << 20)) {
		PkgFail(PkgError::Corrupt, "The outer PFS inode count is implausible.");
	}
	Ps5InodeLayout layout = LayoutForMode(superblock.mode);
	int64_t perBlock = superblock.blockSize / layout.size;
	if (perBlock == 0) {
		PkgFail(PkgError::Corrupt, "The outer PFS block is too small for its inodes.");
	}
	if (superblock.inodeBlockCount > pfsSize / superblock.blockSize ||
	    superblock.inodeTableBlock > pfsSize / superblock.blockSize) {
		PkgFail(PkgError::Corrupt, "The outer PFS inode table does not fit in the PFS segment.");
	}
	std::vector<uint8_t> table =
	    source->ReadBytes(pfsOffset + superblock.inodeTableBlock * superblock.blockSize,
	                      static_cast<uint64_t>(superblock.inodeBlockCount * superblock.blockSize));
	std::vector<Ps5Inode> inodes;
	inodes.reserve(static_cast<size_t>(superblock.inodeCount));
	for (int64_t i = 0; i < superblock.inodeCount; ++i) {
		int64_t offset =
		    (i / perBlock) * superblock.blockSize + (i % perBlock) * layout.size;
		if (offset < 0 || offset + layout.size > static_cast<int64_t>(table.size())) {
			PkgFail(PkgError::Corrupt, "The outer PFS inode table is short.");
		}
		const uint8_t* record = table.data() + offset;
		Ps5Inode inode;
		inode.direct.assign(DirectBlocks, 0);
		inode.indirect.assign(IndirectLevels, 0);
		const uint8_t* pointers = record + layout.firstPointer;
		std::vector<uint8_t> window(pointers, pointers + layout.stride * (DirectBlocks + IndirectLevels));
		// Bounds-checked pointer extraction.
		for (int k = 0; k < DirectBlocks; ++k) {
			inode.direct[static_cast<size_t>(k)] = layout.Pointer(window, k);
		}
		for (int k = 0; k < IndirectLevels; ++k) {
			inode.indirect[static_cast<size_t>(k)] = layout.Pointer(window, DirectBlocks + k);
		}
		uint64_t size = ReadU64LEBytes(record + 8);
		inode.size =
		    size > static_cast<uint64_t>(INT64_MAX) ? INT64_MAX : static_cast<int64_t>(size);
		inodes.push_back(std::move(inode));
	}
	return std::unique_ptr<Ps5OuterPfs>(
	    new Ps5OuterPfs(std::move(source), pfsOffset, pfsSize, std::move(superblock), layout,
	                    std::move(inodes)));
}

Ps5OuterFile Ps5OuterPfs::OpenFile(uint32_t inodeIndex) const {
	if (inodeIndex >= m_inodes.size()) {
		PkgFail(PkgError::Corrupt, "Outer PFS inode is out of range.");
	}
	const Ps5Inode& node = m_inodes[inodeIndex];
	if (node.size > m_size) {
		PkgFail(PkgError::Corrupt, "Outer PFS inode is larger than the PFS segment.");
	}
	int64_t blockSize = m_superblock.blockSize;
	int64_t count = (node.size + blockSize - 1) / blockSize;
	std::vector<int64_t> blocks;
	blocks.reserve(static_cast<size_t>(std::min<int64_t>(count, 1 << 20)));
	for (int i = 0; i < DirectBlocks && static_cast<int64_t>(blocks.size()) < count; ++i) {
		blocks.push_back(node.direct[static_cast<size_t>(i)]);
	}
	int64_t perBlock = blockSize / m_layout.stride;
	int level = 0;
	std::function<void(int64_t, int)> walk = [&](int64_t block, int depth) {
		std::vector<uint8_t> buffer =
		    m_source->ReadBytes(BlockOffset(m_base, block, blockSize),
		                        static_cast<uint64_t>(blockSize));
		for (int64_t i = 0; i < perBlock && static_cast<int64_t>(blocks.size()) < count; ++i) {
			int64_t pointer = m_layout.Pointer(buffer, static_cast<int>(i));
			if (depth == 0) {
				blocks.push_back(pointer);
			} else {
				// Recurse one level down; depth is bounded (<=3) so stack use is small.
				std::vector<uint8_t> inner =
				    m_source->ReadBytes(BlockOffset(m_base, pointer, blockSize),
				                        static_cast<uint64_t>(blockSize));
				for (int64_t j = 0;
				     j < perBlock && static_cast<int64_t>(blocks.size()) < count; ++j) {
					int64_t sub = m_layout.Pointer(inner, static_cast<int>(j));
					if (depth == 1) {
						blocks.push_back(sub);
					} else {
						PkgFail(PkgError::Corrupt,
						         "Unsupported outer PFS indirection depth.");
					}
				}
			}
		}
	};
	while (static_cast<int64_t>(blocks.size()) < count) {
		if (level >= 3) {
			PkgFail(PkgError::Corrupt, "An outer PFS file needs more than triple-indirect blocks.");
		}
		if (level >= static_cast<int>(node.indirect.size())) {
			PkgFail(PkgError::Corrupt, "Outer PFS indirect block is missing.");
		}
		walk(node.indirect[static_cast<size_t>(level)], level);
		++level;
	}
	return Ps5OuterFile(m_source, m_base, blockSize, std::move(blocks), node.size);
}

std::optional<uint32_t> Ps5OuterPfs::Find(const std::string& name) const {
	std::vector<uint8_t> target(name.begin(), name.end());
	std::vector<uint32_t> stack = {0};
	std::vector<char> seen(m_inodes.size(), 0);
	while (!stack.empty()) {
		uint32_t dir = stack.back();
		stack.pop_back();
		if (dir >= seen.size() || seen[dir]) {
			continue;
		}
		seen[dir] = 1;
		Ps5OuterFile file = OpenFile(dir);
		if (file.Size() > MaxOuterDirSize) {
			PkgFail(PkgError::Corrupt, "Outer PFS directory inode is implausibly large.");
		}
		std::vector<Ps5Dirent> entries = Ps5Dirent::Parse(file.ReadAll(), m_superblock.blockSize);
		for (const auto& entry: entries) {
			if (entry.inode >= m_inodes.size() || entry.IsSelfOrParentDirectory()) {
				continue;
			}
			if (entry.kind == DirentDir) {
				stack.push_back(entry.inode);
			} else if (entry.kind == DirentFile && entry.name == target) {
				return entry.inode;
			}
		}
	}
	return std::nullopt;
}

} // namespace Common::Pkg
