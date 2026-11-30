#include "common/pkg/ps5InnerImage.h"

#include "common/pkg/krakenDecoder.h"
#include "common/pkg/packageError.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>
#include <utility>

namespace Common::Pkg {

namespace {

constexpr int InnerInodeSize = 0xA8;
constexpr uint32_t DirentFile = 2;
constexpr uint32_t DirentDir = 3;
constexpr int64_t MaxDirSize = 8LL << 20;
// Real images keep a few MiB of metadata after the last file; a larger tail
// means a corrupt layout.
constexpr int64_t MaxMetaTail = 1LL << 30;
constexpr int MaxDepth = 64;

uint64_t ReadU64LE(const uint8_t* data) {
	uint64_t value = 0;
	for (int i = 7; i >= 0; --i) {
		value = (value << 8) | data[i];
	}
	return value;
}

uint32_t ReadU32LE(const uint8_t* data) {
	return static_cast<uint32_t>(data[0]) | (static_cast<uint32_t>(data[1]) << 8) |
	       (static_cast<uint32_t>(data[2]) << 16) | (static_cast<uint32_t>(data[3]) << 24);
}

uint16_t ReadU16LE(const uint8_t* data) {
	return static_cast<uint16_t>(data[0] | (static_cast<uint16_t>(data[1]) << 8));
}

int64_t ClampToLong(uint64_t value) {
	return value > static_cast<uint64_t>(INT64_MAX) ? INT64_MAX : static_cast<int64_t>(value);
}

std::string Hex(int64_t value) {
	std::ostringstream out;
	out << "0x" << std::uppercase << std::hex << value;
	return out.str();
}

// Strict UTF-8: rejects overlong forms, surrogates and out-of-range code points.
bool IsValidUtf8(const std::vector<uint8_t>& bytes) {
	size_t i = 0;
	while (i < bytes.size()) {
		const uint8_t lead = bytes[i];
		int extra = 0;
		uint32_t code = 0;
		uint32_t minimum = 0;
		if (lead < 0x80) {
			++i;
			continue;
		}
		if ((lead & 0xE0) == 0xC0) {
			extra = 1;
			code = lead & 0x1F;
			minimum = 0x80;
		} else if ((lead & 0xF0) == 0xE0) {
			extra = 2;
			code = lead & 0x0F;
			minimum = 0x800;
		} else if ((lead & 0xF8) == 0xF0) {
			extra = 3;
			code = lead & 0x07;
			minimum = 0x10000;
		} else {
			return false;
		}
		if (i + static_cast<size_t>(extra) >= bytes.size()) {
			return false;
		}
		for (int k = 1; k <= extra; ++k) {
			const uint8_t continuation = bytes[i + static_cast<size_t>(k)];
			if ((continuation & 0xC0) != 0x80) {
				return false;
			}
			code = (code << 6) | (continuation & 0x3F);
		}
		i += static_cast<size_t>(extra) + 1;
		if (code < minimum || code > 0x10FFFF || (code >= 0xD800 && code <= 0xDFFF)) {
			return false;
		}
	}
	return true;
}

// Stands in for SharpEmu's ResolveSafe validation: refuse separators, ".", ".."
// and characters that are reserved on Windows hosts.
void ValidateName(const std::string& name) {
	if (name.empty() || name == "." || name == "..") {
		PkgFail(PkgError::Corrupt, "An inner file name is unsafe.");
	}
	for (unsigned char c : name) {
		if (c < 0x20 || c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' ||
		    c == '"' || c == '<' || c == '>' || c == '|') {
			PkgFail(PkgError::Corrupt, "An inner file name is unsafe.");
		}
	}
}

} // namespace

std::string Ps5InnerFile::Path() const {
	std::string path;
	for (const auto& component : components) {
		if (!path.empty()) {
			path += '/';
		}
		path += component;
	}
	return path;
}

Ps5InnerImage::Ps5InnerImage(Ps5OuterFile image, std::vector<UBlock> blocks,
                             std::vector<uint64_t> boundaries, int64_t mount)
    : m_image(std::move(image)),
      m_blocks(std::move(blocks)),
      m_boundaries(std::move(boundaries)),
      m_mount(mount),
      m_defaultReader(*this) {}

std::unique_ptr<Ps5InnerImage> Ps5InnerImage::Open(const Ps5OuterFile& image,
                                                   const std::vector<uint8_t>& napsBlob) {
	Ps5Naps layout = Ps5Naps::Parse(napsBlob);
	const int64_t mount = layout.MountSize();
	if (mount == 0) {
		PkgFail(PkgError::Corrupt, "The NAPS layout has no mount size entry.");
	}

	// Keep the one table placement whose blocks cover the mount exactly.
	std::vector<std::vector<UBlock>> walks;
	std::vector<std::string> problems;
	for (const auto& candidate : layout.Candidates()) {
		try {
			walks.push_back(WalkBlocks(layout, candidate.cblocks, mount));
		} catch (const PkgException& exception) {
			problems.push_back(std::string("table at ") + Hex(candidate.start) + ": " +
			                   exception.what());
		}
	}
	if (walks.size() > 1) {
		PkgFail(PkgError::Corrupt,
		        "Two NAPS CblockInfo placements both map the whole image; refusing to guess.");
	}
	if (walks.empty()) {
		std::string message;
		for (size_t i = 0; i < problems.size(); ++i) {
			if (i != 0) {
				message += "; ";
			}
			message += problems[i];
		}
		PkgFail(PkgError::Corrupt, message);
	}

	std::vector<UBlock> blocks = std::move(walks[0]);
	for (const auto& block : blocks) {
		if (block.onDisk < 0 || block.onDisk > image.Size() ||
		    static_cast<uint64_t>(block.compressed) >
		        static_cast<uint64_t>(image.Size() - block.onDisk)) {
			PkgFail(PkgError::Corrupt, "An inner PFS block lies past the end of pfs_image.dat.");
		}
	}

	std::vector<uint64_t> boundaries;
	boundaries.reserve(layout.FileOffsets().size());
	for (const auto& entry : layout.FileOffsets()) {
		boundaries.push_back(entry.uncompressedOffset);
	}
	return std::unique_ptr<Ps5InnerImage>(
	    new Ps5InnerImage(image, std::move(blocks), std::move(boundaries), mount));
}

std::vector<Ps5InnerImage::UBlock> Ps5InnerImage::WalkBlocks(
    const Ps5Naps& layout, const std::vector<NapsCblock>& records, int64_t mount) {
	std::vector<UBlock> output;
	output.reserve(static_cast<size_t>(
	    std::min<int64_t>(layout.Counts().numUblocks + 16LL, 1LL << 20)));
	int64_t onDisk = 0;
	int64_t uncompressed = 0;
	size_t i = 0;
	while (i < records.size()) {
		const NapsCblock& record = records[i];
		if (record.isRunBase) {
			if (i + 1 >= records.size() || records[i + 1].isRunBase) {
				PkgFail(PkgError::Corrupt,
				        "A NAPS run base is not followed by a data record.");
			}
			onDisk = record.RunOnDisk(records[i + 1]);
			++i;
			continue;
		}

		AppendSparse(layout, mount, uncompressed, output);
		if (uncompressed >= mount || i + 1 >= records.size()) {
			break;
		}

		const int64_t fileEnd = layout.NextBoundary(uncompressed, mount);
		const int64_t length = std::min<int64_t>(
		    Ps5Naps::UblockSize, std::max<int64_t>(fileEnd - uncompressed, 0));
		if (length == 0) {
			break;
		}

		// The next record's offset within its 256 KiB block marks where this
		// block's stored bytes end, for stored and Kraken blocks alike.
		int64_t diff = static_cast<int64_t>(records[i + 1].coffsetMod) -
		               static_cast<int64_t>(record.coffsetMod);
		if (diff <= 0) {
			diff += Ps5Naps::UblockSize;
		}

		output.push_back({uncompressed, onDisk, static_cast<uint32_t>(diff),
		                  static_cast<uint32_t>(length),
		                  record.IsKraken() || diff != length, record.EvenComp(),
		                  record.KrakenFlags()});
		onDisk += diff;
		uncompressed += length;
		if (uncompressed >= mount) {
			break;
		}
		++i;
	}

	AppendSparse(layout, mount, uncompressed, output);
	if (uncompressed != mount) {
		PkgFail(PkgError::Corrupt, "NAPS blocks cover " + Hex(uncompressed) +
		                               " bytes, but the mount size is " + Hex(mount) + ".");
	}
	return output;
}

void Ps5InnerImage::AppendSparse(const Ps5Naps& layout, int64_t mount, int64_t& uncompressed,
                                 std::vector<UBlock>& output) {
	while (uncompressed < mount) {
		const std::optional<NapsFileOffset> entry = layout.FirstAtOrAfter(uncompressed);
		if (!entry || entry->kind != Ps5Naps::KindMount ||
		    entry->uncompressedOffset != static_cast<uint64_t>(uncompressed)) {
			return;
		}
		const int64_t end = layout.NextBoundary(uncompressed, mount);
		const int64_t length = std::min<int64_t>(Ps5Naps::UblockSize, end - uncompressed);
		if (length <= 0) {
			PkgFail(PkgError::Corrupt,
			        "An empty sparse region lies at " + Hex(uncompressed) + ".");
		}
		output.push_back({uncompressed, 0, 0, static_cast<uint32_t>(length), false, 0, 0});
		uncompressed += length;
	}
}

std::optional<int64_t> Ps5InnerImage::FindSuperblock(const std::vector<uint8_t>& buffer,
                                                      int64_t mount) {
	for (int64_t offset = 0; offset + 0x40 <= static_cast<int64_t>(buffer.size());
	     offset += 0x10000) {
		const uint8_t* span = buffer.data() + offset;
		// 0x30 holds the inode count; the image's total block count (the field
		// that must match the NAPS mount size) is at 0x38.
		const uint64_t inodes = ReadU64LE(span + 0x30);
		const uint64_t blocks = ReadU64LE(span + 0x38);
		if (ReadU64LE(span) != 2 || ReadU64LE(span + 8) != Ps5PfsSuperblock::PfsMagic ||
		    inodes == 0 || blocks == 0) {
			continue;
		}
		const uint64_t blockSize = ReadU32LE(span + 0x20);
		if (blocks * blockSize == static_cast<uint64_t>(mount)) {
			return offset;
		}
		if (std::getenv("KYTY_PKG_DEBUG") != nullptr) {
			std::fprintf(stderr,
			             "[pkg] sb candidate off=0x%llx ver=%llu magic=0x%llx "
			             "blockSize=0x%llx blocks=%llu mount=0x%llx prod=0x%llx\n",
			             static_cast<unsigned long long>(offset),
			             static_cast<unsigned long long>(ReadU64LE(span)),
			             static_cast<unsigned long long>(ReadU64LE(span + 8)),
			             static_cast<unsigned long long>(blockSize),
			             static_cast<unsigned long long>(blocks),
			             static_cast<unsigned long long>(mount),
			             static_cast<unsigned long long>(blocks * blockSize));
		}
	}
	return std::nullopt;
}

Ps5InnerImage::Tree Ps5InnerImage::Tree::Parse(const std::vector<uint8_t>& tail,
                                               int64_t superblockOffset, int64_t tailBase) {
	if (superblockOffset < 0 ||
	    static_cast<uint64_t>(superblockOffset) + 0x40 > tail.size()) {
		PkgFail(PkgError::Corrupt, "The inner superblock is truncated.");
	}
	const uint8_t* sb = tail.data() + superblockOffset;
	const uint64_t blockSize = ReadU32LE(sb + 0x20);
	const uint64_t count = ReadU64LE(sb + 0x30);
	const uint16_t mode = ReadU16LE(sb + 0x1C);
	if (blockSize == 0 || blockSize % 0x1000 != 0 || blockSize > (1 << 20) || count == 0 ||
	    count > 1'000'000) {
		PkgFail(PkgError::Corrupt, "The inner superblock has invalid geometry.");
	}
	// Mode 0x10 is the compact flat layout: an inode stores the byte address of
	// its data at 0x60 instead of signed block pointers.
	if ((mode & 0x13) != 0x10) {
		PkgFail(PkgError::Corrupt, "Unsupported inner PFS mode (only the flat layout is known).");
	}

	const int64_t perBlock = static_cast<int64_t>(blockSize) / InnerInodeSize;
	const int64_t table = superblockOffset + static_cast<int64_t>(blockSize);
	std::vector<InnerInode> inodes;
	inodes.reserve(static_cast<size_t>(count));
	for (uint64_t i = 0; i < count; ++i) {
		const int64_t at = table + static_cast<int64_t>(i / static_cast<uint64_t>(perBlock)) *
		                               static_cast<int64_t>(blockSize) +
		                           static_cast<int64_t>(i % static_cast<uint64_t>(perBlock)) *
		                               InnerInodeSize;
		if (at < 0 || at + InnerInodeSize > static_cast<int64_t>(tail.size())) {
			PkgFail(PkgError::Corrupt, "The inner inode table is truncated.");
		}
		const uint8_t* record = tail.data() + at;
		inodes.push_back({ReadU16LE(record), ClampToLong(ReadU64LE(record + 8)),
		                  ClampToLong(ReadU64LE(record + 0x60))});
	}
	return Tree(tail, tailBase, static_cast<int>(blockSize), std::move(inodes));
}

Ps5InnerImage::Tree::Tree(const std::vector<uint8_t>& tail, int64_t tailBase, int blockSize,
                          std::vector<InnerInode> inodes)
    : m_tail(&tail),
      m_tailBase(tailBase),
      m_blockSize(blockSize),
      m_inodes(std::move(inodes)) {}

std::optional<std::vector<uint8_t>> Ps5InnerImage::Tree::Local(int64_t logical,
                                                               int64_t size) const {
	const int64_t start = logical - m_tailBase;
	const int64_t length = static_cast<int64_t>(m_tail->size());
	if (start < 0 || size < 0 || start > length || size > length - start) {
		return std::nullopt;
	}
	return std::vector<uint8_t>(m_tail->begin() + start, m_tail->begin() + start + size);
}

std::vector<Ps5InnerFile> Ps5InnerImage::ListFiles() {
	// Metadata follows the last file boundary below the mount size.
	int64_t metaBase = 0;
	for (uint64_t boundary : m_boundaries) {
		if (boundary > 0 && boundary < static_cast<uint64_t>(m_mount) &&
		    static_cast<int64_t>(boundary) > metaBase) {
			metaBase = static_cast<int64_t>(boundary);
		}
	}

	const auto first = std::partition_point(
	    m_blocks.begin(), m_blocks.end(), [metaBase](const UBlock& block) {
		    return block.logical + static_cast<int64_t>(block.uncompressed) <= metaBase;
	    });
	if (first == m_blocks.end()) {
		PkgFail(PkgError::Corrupt, "There are no blocks after the last file.");
	}

	int64_t tailBase = first->logical;
	int64_t tailLength = m_mount - tailBase;
	if (tailBase >= 0 && tailBase <= m_mount && tailLength > MaxMetaTail) {
		// The last file boundary can sit far below the superblock when the image
		// interleaves sparse regions with files.  Search backwards from the mount
		// in bounded windows for the superblock instead of failing on the size of
		// the whole region.
		constexpr int64_t kWindow = 64LL << 20;
		const int64_t lowest = std::max<int64_t>(0, m_mount - 4 * MaxMetaTail);
		for (int64_t windowEnd = m_mount; windowEnd > lowest; windowEnd -= kWindow) {
			const int64_t windowStart = std::max<int64_t>(lowest, windowEnd - kWindow);
			std::vector<uint8_t> window =
			    ReadBytes(windowStart, static_cast<size_t>(windowEnd - windowStart));
			if (FindSuperblock(window, m_mount).has_value()) {
				tailBase = windowStart;
				tailLength = windowEnd - windowStart;
				break;
			}
			if (windowStart == lowest) {
				break;
			}
		}
	}
	if (tailBase < 0 || tailBase > m_mount || tailLength > MaxMetaTail) {
		if (std::getenv("KYTY_PKG_DEBUG") != nullptr) {
			std::fprintf(stderr,
			             "[pkg] tailBase=0x%llx mount=0x%llx tailLength=0x%llx "
			             "maxTail=0x%llx blocks=%zu firstIndex=%lld\n",
			             static_cast<unsigned long long>(tailBase),
			             static_cast<unsigned long long>(m_mount),
			             static_cast<unsigned long long>(tailLength),
			             static_cast<unsigned long long>(MaxMetaTail),
			             m_blocks.size(), static_cast<long long>(metaBase));
		}
		PkgFail(PkgError::Corrupt,
		        "The inner image metadata after the last file is implausibly large.");
	}

	const std::vector<uint8_t> tail = ReadBytes(tailBase, static_cast<size_t>(tailLength));
	const std::optional<int64_t> superblockOffset = FindSuperblock(tail, m_mount);
	if (!superblockOffset) {
		PkgFail(PkgError::Corrupt, "No inner PFS superblock covers the image.");
	}
	Tree tree = Tree::Parse(tail, *superblockOffset, tailBase);
	std::vector<Ps5InnerFile> files;
	std::vector<char> seen(tree.Inodes().size(), 0);
	WalkDir(tree, 0, {}, false, files, seen, 0);
	if (files.empty()) {
		PkgFail(PkgError::Corrupt, "The inner tree has no files under uroot.");
	}
	return files;
}

void Ps5InnerImage::WalkDir(const Tree& tree, uint32_t inode,
                            const std::vector<std::string>& path, bool underUroot,
                            std::vector<Ps5InnerFile>& files, std::vector<char>& seen,
                            int depth) {
	if (depth > MaxDepth) {
		PkgFail(PkgError::Corrupt, "The inner directory tree is too deep.");
	}
	if (inode >= tree.Inodes().size()) {
		PkgFail(PkgError::Corrupt, "An inner inode is out of range.");
	}
	if (seen[inode]) {
		// Already walked (a hard link or a cycle): nothing new below it.
		return;
	}
	seen[inode] = 1;

	const InnerInode& dir = tree.Inodes()[inode];
	if (!dir.IsDirectory() || dir.size == 0 || dir.size > MaxDirSize) {
		PkgFail(PkgError::Corrupt, "An inner inode is not a readable directory.");
	}

	const std::optional<std::vector<uint8_t>> local = tree.Local(dir.logical, dir.size);
	const std::vector<uint8_t> bytes = local ? *local : ReadBytes(dir.logical, static_cast<size_t>(dir.size));

	for (const auto& entry : Ps5Dirent::Parse(bytes, tree.BlockSize())) {
		if (entry.IsSelfOrParentDirectory()) {
			continue;
		}
		if (!IsValidUtf8(entry.name)) {
			PkgFail(PkgError::Corrupt, "An inner file name is not valid UTF-8.");
		}
		const std::string name(reinterpret_cast<const char*>(entry.name.data()),
		                       entry.name.size());
		if (entry.inode >= tree.Inodes().size()) {
			PkgFail(PkgError::Corrupt, "An inner directory entry has an out-of-range inode.");
		}

		const bool isUroot = !underUroot && path.empty() && name == "uroot";
		if (!underUroot && !isUroot) {
			continue;
		}
		ValidateName(name);
		std::vector<std::string> childPath = path;
		if (!isUroot) {
			childPath.push_back(name);
		}

		if (entry.kind == DirentDir) {
			WalkDir(tree, entry.inode, childPath, true, files, seen, depth + 1);
		} else if (entry.kind == DirentFile) {
			const InnerInode& child = tree.Inodes()[entry.inode];
			if (child.logical < 0 || child.size < 0 || child.logical > m_mount ||
			    child.size > m_mount - child.logical) {
				PkgFail(PkgError::Corrupt,
				        "An inner file runs past the end of the inner image.");
			}
			files.push_back({std::move(childPath), child.logical, child.size});
		}
	}
}

void Ps5InnerImage::ReadAt(int64_t logical, std::span<uint8_t> buffer) {
	size_t done = 0;
	m_defaultReader.CopyTo(
	    logical, static_cast<int64_t>(buffer.size()),
	    [&buffer, &done](const uint8_t* chunk, size_t count) {
		    std::copy(chunk, chunk + count, buffer.data() + done);
		    done += count;
	    });
}

std::vector<uint8_t> Ps5InnerImage::ReadBytes(int64_t logical, size_t size) {
	if (size > static_cast<size_t>(INT64_MAX)) {
		PkgFail(PkgError::Corrupt, "An inner image read is too large.");
	}
	std::vector<uint8_t> bytes(size);
	if (!bytes.empty()) {
		ReadAt(logical, bytes);
	}
	return bytes;
}

void Ps5InnerImage::CopyTo(int64_t logical, int64_t size, const SpanAction& sink) {
	m_defaultReader.CopyTo(logical, size, sink);
}

int64_t Ps5InnerImage::SourceEnd(int64_t logical, int64_t size) const {
	if (size <= 0) {
		return 0;
	}
	if (logical < 0 || size > INT64_MAX - logical) {
		PkgFail(PkgError::Corrupt, "An inner image range overflows.");
	}
	const int64_t stop = logical + size;
	int64_t end = 0;
	for (size_t index = FindBlock(logical); index < m_blocks.size() &&
	                                        m_blocks[index].logical < stop;
	     ++index) {
		const UBlock& block = m_blocks[index];
		if (block.compressed != 0) {
			end = std::max(end, m_image.SourceEnd(block.onDisk,
			                                     static_cast<int64_t>(block.compressed)));
		}
	}
	return end;
}

const Ps5InnerImage::UBlock& Ps5InnerImage::GetBlock(size_t index) const {
	if (index >= m_blocks.size()) {
		PkgFail(PkgError::Corrupt, "An inner block index is out of range.");
	}
	return m_blocks[index];
}

size_t Ps5InnerImage::FindBlock(int64_t logical) const {
	const auto it = std::partition_point(m_blocks.begin(), m_blocks.end(),
	                                     [logical](const UBlock& block) {
		                                         return block.logical +
		                                                    static_cast<int64_t>(
		                                                        block.uncompressed) <=
		                                                logical;
	                                     });
	if (it == m_blocks.end() || it->logical > logical) {
		PkgFail(PkgError::Corrupt, "No inner block covers the requested offset.");
	}
	return static_cast<size_t>(it - m_blocks.begin());
}

void Ps5InnerImage::BlockReader::CopyTo(int64_t logical, int64_t size, const SpanAction& sink) {
	if (logical < 0 || size < 0 || size > INT64_MAX - logical) {
		PkgFail(PkgError::Corrupt, "An inner image range overflows.");
	}
	int64_t position = logical;
	const int64_t end = logical + size;
	while (position < end) {
		const size_t index = m_owner.FindBlock(position);
		const UBlock& block = m_owner.GetBlock(index);
		const int64_t within = position - block.logical;
		if (within < 0 || static_cast<uint64_t>(within) >= block.uncompressed) {
			PkgFail(PkgError::Corrupt, "An inner block range is inconsistent.");
		}
		const size_t count = static_cast<size_t>(
		    std::min<int64_t>(block.uncompressed - within, end - position));
		if (count == 0) {
			PkgFail(PkgError::Corrupt, "An inner block range made no progress.");
		}
		LoadBlock(index);
		sink(m_decoded.data() + static_cast<size_t>(within), count);
		position += static_cast<int64_t>(count);
	}
}

void Ps5InnerImage::BlockReader::LoadBlock(size_t index) {
	if (m_cachedIndex == index) {
		return;
	}
	m_cachedIndex = InvalidBlock;
	const UBlock& block = m_owner.GetBlock(index);
	if (m_decoded.size() != block.uncompressed) {
		m_decoded.resize(block.uncompressed);
	}
	DecodeBlock(index, m_decoded);
	m_cachedIndex = index;
}

void Ps5InnerImage::BlockReader::DecodeBlock(size_t index, std::span<uint8_t> destination) {
	const UBlock& block = m_owner.GetBlock(index);
	if (destination.size() != block.uncompressed) {
		PkgFail(PkgError::Corrupt, "The destination does not match the inner block size.");
	}
	if (block.compressed == 0) {
		// A sparse block reads as zeros and loads no stored bytes.
		std::fill(destination.begin(), destination.end(), uint8_t{0});
		return;
	}
	if (m_payload.size() != block.compressed) {
		m_payload.resize(block.compressed);
	}
	m_owner.m_image.ReadExactAt(m_payload.data(), m_payload.size(), block.onDisk);
	if (m_payload.size() == destination.size()) {
		// Stored block (including blocks marked Kraken but kept raw).
		std::copy(m_payload.begin(), m_payload.end(), destination.begin());
		return;
	}
	// Kraken block: decode with the verified general single-chunk path. Any
	// unverified variant or corrupt input propagates as an exception; no zeros
	// or partial bytes are substituted. The suffix keeps the NAPS geometry in
	// the diagnostic, as the old refusal did.
	const std::string context =
	    "block at " + Hex(block.logical) + ", stored at " + Hex(block.onDisk) + ", " +
	    std::to_string(block.compressed) + " -> " + std::to_string(block.uncompressed) +
	    " bytes, flags " + Hex(block.flags) + ", evenComp " +
	    std::to_string(block.evenComp);
	KrakenDispatch::DecodeKrakenBlock(m_payload, block.uncompressed, block.evenComp,
	                                  block.flags, destination, context);
}

} // namespace Common::Pkg
