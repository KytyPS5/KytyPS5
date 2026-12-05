#include "common/archive.h"

#include "common/file.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// Reader for the SharpEmu-style fake .pkg container (see sharpemu-demo pkg.py):
//   .pkg file = FIH header | outer PFS image (plain mode) | CNT trailer
//   outer PFS root holds "pfs_image.dat" (the inner PFS image) and
//   "naps_pkg_layout.dat" (not needed: the inner image uses flat logical offsets).
//   inner PFS metadata (superblock, inode table, directory data) sits after the
//   file data; it is located by scanning block-aligned offsets for the PFS magic.
// Retail PS5 .pkg files ("\x7FPKG") are encrypted/signed and rejected.

namespace Common {
namespace {

constexpr std::string_view FihMagic     = "\x7f" "FIH";
constexpr std::string_view RetailPkgMagic = "\x7f" "PKG";
constexpr uint64_t         FihPfsOffset = 0x10;
constexpr uint64_t         FihPfsSize   = 0x18;

constexpr uint64_t PfsVersion   = 2;
constexpr uint64_t PfsMagic     = 20130315;
constexpr uint64_t PfsBlockSize = 0x10000;
constexpr uint16_t PfsOuterMode = 0x4;  // plain
constexpr uint16_t PfsInnerMode = 0x10; // flat

constexpr size_t   InodeSize     = 0xA8;
constexpr size_t   InodePointers = 0x64;
constexpr uint32_t DirectPointers = 12;
constexpr uint32_t IndirectPointers = 5;
constexpr uint16_t InodeDirMode  = 0x41ED;
constexpr uint16_t InodeFileMode = 0x81A4;
constexpr uint32_t DirentFile    = 2;
constexpr uint32_t DirentDir     = 3;

constexpr uint64_t MaxInodeCount        = 1u << 24;
constexpr uint64_t MaxScanBlocks        = 1u << 18; // 16 GiB of inner image
constexpr uint64_t MaxDirectoryDataSize = 64u << 20;
constexpr uint64_t ReadChunkSize        = 16u << 20;

uint16_t Read16(const uint8_t* p) {
	uint16_t v;
	std::memcpy(&v, p, sizeof(v));
	return v;
}
uint32_t Read32(const uint8_t* p) {
	uint32_t v;
	std::memcpy(&v, p, sizeof(v));
	return v;
}
uint64_t Read64(const uint8_t* p) {
	uint64_t v;
	std::memcpy(&v, p, sizeof(v));
	return v;
}

std::string Hex(uint64_t value) {
	char buffer[16];
	std::snprintf(buffer, sizeof(buffer), "%llx", static_cast<unsigned long long>(value));
	return buffer;
}

struct PfsHeader {
	uint64_t inode_count   = 0;
	uint64_t total_blocks  = 0;
	uint64_t table_blocks  = 0;
	uint64_t table_block   = 0; // block index of the inode table
};

struct OuterInode {
	uint16_t            mode = 0;
	uint64_t            size = 0;
	std::vector<uint32_t> blocks;
};

struct InnerNode {
	uint16_t mode    = 0;
	uint64_t size    = 0;
	uint64_t logical = 0;
};

struct DirItem {
	std::string name;
	uint64_t    inode   = 0;
	bool        is_dir  = false;
};

class PkgArchiveReader final: public ArchiveReader {
public:
	static std::unique_ptr<PkgArchiveReader> Open(const std::filesystem::path& path,
	                                              std::string* error) {
		auto reader = std::make_unique<PkgArchiveReader>();
		if (!reader->m_pkg.Open(path, File::Mode::Read) || reader->m_pkg.IsInvalid()) {
			SetError(error, "cannot open file");
			return nullptr;
		}
		if (!reader->Initialize(error)) {
			return nullptr;
		}
		return reader;
	}

	std::optional<Entry> Find(std::string_view member) override {
		std::lock_guard lock(m_mutex);
		return Resolve(member);
	}

	std::vector<File::DirEntry> List(std::string_view member) override {
		std::lock_guard lock(m_mutex);
		uint64_t        inode = kRootInode;
		if (!member.empty() && member != ".") {
			const auto found = Resolve(member);
			if (!found || found->is_file) {
				return {};
			}
			inode = found->id;
		}
		const auto items = GetDirItems(inode);
		if (items == nullptr) {
			return {};
		}
		std::vector<File::DirEntry> result;
		result.reserve(items->size());
		for (const auto& item: *items) {
			// Match Find/Resolve: the inode mode is authoritative over the
			// directory-record kind.
			bool is_file = !item.is_dir;
			if (const auto* node = GetInnerNode(item.inode); node != nullptr) {
				is_file = node->mode != InodeDirMode;
			}
			result.push_back({item.name, is_file});
		}
		return result;
	}

	uint64_t Read(uint64_t id, uint64_t offset, uint32_t size, void* data) override {
		if (data == nullptr || size == 0) {
			return 0;
		}
		std::lock_guard lock(m_mutex);
		const auto      node = GetInnerNode(id);
		if (node == nullptr || offset >= node->size) {
			return 0;
		}
		const auto count = std::min<uint64_t>(size, node->size - offset);
		return ReadInnerAt(node->logical + offset, count, data);
	}

private:
	static constexpr uint64_t kRootInode = 1; // "uroot" directory

	// Caller must hold m_mutex.
	std::optional<Entry> Resolve(std::string_view member) {
		uint64_t inode = kRootInode;
		size_t   pos   = 0;
		for (;;) {
			const auto slash = member.find('/', pos);
			const auto end   = slash == std::string_view::npos ? member.size() : slash;
			const auto name  = member.substr(pos, end - pos);
			const bool  last = slash == std::string_view::npos;
			pos               = last ? member.size() + 1 : slash + 1;
			if (!name.empty() && name != ".") {
				if (name == "..") {
					return {};
				}
				const auto items = GetDirItems(inode);
				if (items == nullptr) {
					return {};
				}
				const auto it = std::ranges::find_if(*items, [&](const DirItem& item) {
					return item.name == name;
				});
				if (it == items->end()) {
					return {};
				}
				inode = it->inode;
				if (!last) {
					const auto node = GetInnerNode(inode);
					if (node == nullptr || node->mode != InodeDirMode) {
						return {};
					}
				}
			}
			if (last) {
				break;
			}
		}
		const auto node = GetInnerNode(inode);
		if (node == nullptr) {
			return {};
		}
		return Entry {inode, node->size, node->mode != InodeDirMode};
	}

	static void SetError(std::string* error, const char* message) {
		if (error != nullptr) {
			*error = message;
		}
	}
	static void SetError(std::string* error, const std::string& message) {
		if (error != nullptr) {
			*error = message;
		}
	}

	bool Initialize(std::string* error) {
		uint8_t header[0x100] {};
		if (!ReadPkgAt(0, sizeof(header), header)) {
			SetError(error, "failed to read package header");
			return false;
		}
		if (std::memcmp(header, FihMagic.data(), FihMagic.size()) != 0) {
			if (std::memcmp(header, RetailPkgMagic.data(), RetailPkgMagic.size()) == 0) {
				SetError(error,
				         "retail PS5 PKG packages are encrypted and signed; only "
				         "unencrypted SharpEmu-style packages are supported");
			} else {
				SetError(error, "not a SharpEmu-style PKG package (missing FIH header)");
			}
			return false;
		}

		m_pfs_offset = Read64(header + FihPfsOffset);
		m_pfs_size   = Read64(header + FihPfsSize);
		const auto file_size = m_pkg.Size();
		// Compare against the remaining file size: m_pfs_offset + m_pfs_size could wrap.
		if (m_pfs_offset >= file_size || m_pfs_size == 0 ||
		    m_pfs_size > file_size - m_pfs_offset || m_pfs_size < PfsBlockSize ||
		    m_pfs_size % PfsBlockSize != 0) {
			SetError(error, "invalid PKG header (bad PFS offset/size)");
			return false;
		}

		uint8_t pfs_header[0xE0] {};
		if (!ReadPkgAt(m_pfs_offset, sizeof(pfs_header), pfs_header)) {
			SetError(error, "failed to read outer PFS header");
			return false;
		}
		if (Read64(pfs_header) != PfsVersion || Read64(pfs_header + 8) != PfsMagic) {
			SetError(error, "invalid outer PFS header (bad magic)");
			return false;
		}
		const auto mode = Read16(pfs_header + 0x1C);
		if (mode != PfsOuterMode) {
			SetError(error, "outer PFS payload is not plain (mode 0x" + Hex(mode) +
			                "); encrypted packages are not supported");
			return false;
		}
		const auto block_size = Read32(pfs_header + 0x20);
		if (block_size != PfsBlockSize) {
			SetError(error, "unsupported PFS block size 0x" + Hex(block_size));
			return false;
		}
		m_outer_header.inode_count  = Read64(pfs_header + 0x30);
		m_outer_header.total_blocks = Read64(pfs_header + 0x38);
		m_outer_header.table_blocks = Read64(pfs_header + 0x40);
		m_outer_header.table_block  = Read64(pfs_header + 0xD8);
		if (m_outer_header.inode_count == 0 || m_outer_header.inode_count > MaxInodeCount) {
			SetError(error, "invalid outer PFS inode count");
			return false;
		}
		// The inode table must fit inside the outer PFS image, and hold every inode.
		const auto pfs_blocks = m_pfs_size / PfsBlockSize;
		m_pfs_blocks          = pfs_blocks;
		const auto inodes_per_block = PfsBlockSize / InodeSize;
		if (m_outer_header.table_block > pfs_blocks ||
		    m_outer_header.table_blocks > pfs_blocks - m_outer_header.table_block ||
		    m_outer_header.inode_count > m_outer_header.table_blocks * inodes_per_block ||
		    m_outer_header.total_blocks > pfs_blocks) {
			SetError(error, "invalid outer PFS inode table");
			return false;
		}

		// Locate "pfs_image.dat" in the outer root directory (inode 0).
		const auto root_inode = ReadOuterInode(0);
		if (!root_inode || root_inode->mode != InodeDirMode) {
			SetError(error, "outer PFS root is not a directory");
			return false;
		}
		std::vector<uint8_t> root_data;
		if (!ReadOuterData(*root_inode, root_data)) {
			SetError(error, "failed to read outer root directory");
			return false;
		}
		const auto root_entries = ParseDirData(root_data);
		if (!root_entries) {
			SetError(error, "malformed outer root directory");
			return false;
		}
		uint64_t image_inode = 0;
		for (const auto& item: *root_entries) {
			if (item.name == "pfs_image.dat" && !item.is_dir) {
				image_inode = item.inode;
				break;
			}
		}
		if (image_inode == 0) {
			SetError(error, "package does not contain pfs_image.dat");
			return false;
		}
		const auto image = ReadOuterInode(image_inode);
		if (!image || image->mode != InodeFileMode || image->size == 0 ||
		    image->blocks.empty() || image->size > file_size) {
			SetError(error, "invalid pfs_image.dat entry");
			return false;
		}
		m_inner_blocks = std::move(image->blocks);
		m_inner_size   = image->size;

		if (!FindInnerMetadata(error)) {
			return false;
		}

		const auto root = GetInnerNode(kRootInode);
		if (!root || root->mode != InodeDirMode) {
			SetError(error, "inner PFS root (uroot) is not a directory");
			return false;
		}
		return true;
	}

	// raw file access

	bool ReadPkgAt(uint64_t offset, uint64_t size, void* data) {
		auto* out = static_cast<uint8_t*>(data);
		uint64_t done = 0;
		while (done < size) {
			const auto chunk = static_cast<uint32_t>(
			    std::min<uint64_t>(ReadChunkSize, size - done));
			if (!m_pkg.Seek(offset + done)) {
				return false;
			}
			uint32_t got = 0;
			m_pkg.Read(out + done, chunk, &got);
			if (got == 0) {
				return false;
			}
			done += got;
			if (got < chunk) {
				return false;
			}
		}
		return true;
	}

	// Reads `size` bytes at `offset` within the outer PFS image via the block
	// list of an outer inode (files and directories share the layout).
	uint64_t ReadOuterBlocksAt(const std::vector<uint32_t>& blocks, uint64_t offset,
	                           uint64_t size, void* data) {
		auto*       out  = static_cast<uint8_t*>(data);
		uint64_t    done = 0;
		const auto& block_bytes = PfsBlockSize;
		while (done < size) {
			const auto block_index = offset / block_bytes;
			const auto within      = offset % block_bytes;
			if (block_index >= blocks.size()) {
				break;
			}
			const auto chunk = std::min<uint64_t>({block_bytes - within, size - done,
			                                       UINT32_MAX});
			const auto file_offset =
			    m_pfs_offset + static_cast<uint64_t>(blocks[block_index]) * block_bytes + within;
			if (!ReadPkgAt(file_offset, chunk, out + done)) {
				break;
			}
			done += chunk;
			offset += chunk;
		}
		return done;
	}

	// Inner image offset == pfs_image.dat file offset.
	uint64_t ReadInnerAt(uint64_t offset, uint64_t size, void* data) {
		return ReadOuterBlocksAt(m_inner_blocks, offset, size, data);
	}

	// outer PFS

	std::optional<OuterInode> ReadOuterInode(uint64_t index) {
		if (index >= m_outer_header.inode_count) {
			return std::nullopt;
		}
		const auto per_block = PfsBlockSize / InodeSize;
		const auto offset    = m_pfs_offset + m_outer_header.table_block * PfsBlockSize +
		                    (index / per_block) * PfsBlockSize + (index % per_block) * InodeSize;
		uint8_t    raw[InodeSize] {};
		if (!ReadPkgAt(offset, sizeof(raw), raw)) {
			return std::nullopt;
		}

		OuterInode inode;
		inode.mode = Read16(raw);
		inode.size = Read64(raw + 8);

		const auto pointer_at = [&](uint32_t i) {
			return Read32(raw + InodePointers + i * sizeof(uint32_t));
		};
		const auto expected_blocks =
		    inode.size == 0 ? 0 : (inode.size + PfsBlockSize - 1) / PfsBlockSize;
		inode.blocks.reserve(static_cast<size_t>(std::min<uint64_t>(expected_blocks, 4096)));
		for (uint32_t i = 0; i < DirectPointers && inode.blocks.size() < expected_blocks; ++i) {
			if (const auto block = pointer_at(i); block != 0) {
				// Block numbers index the outer PFS image; reject indices past its
				// declared extent so reads cannot reach the CNT trailer or beyond.
				if (block >= m_pfs_blocks) {
					return std::nullopt;
				}
				inode.blocks.push_back(block);
			}
		}
		for (uint32_t i = 0; i < IndirectPointers && inode.blocks.size() < expected_blocks; ++i) {
			const auto indirect = pointer_at(DirectPointers + i);
			if (indirect == 0) {
				continue;
			}
			if (indirect >= m_pfs_blocks) {
				return std::nullopt;
			}
			std::vector<uint32_t> entries(PfsBlockSize / sizeof(uint32_t));
			const auto file_offset = m_pfs_offset + static_cast<uint64_t>(indirect) * PfsBlockSize;
			if (!ReadPkgAt(file_offset, entries.size() * sizeof(uint32_t), entries.data())) {
				return std::nullopt;
			}
			for (const auto block: entries) {
				if (block == 0 || inode.blocks.size() >= expected_blocks) {
					break;
				}
				if (block >= m_pfs_blocks) {
					return std::nullopt;
				}
				inode.blocks.push_back(block);
			}
		}
		return inode;
	}

	// Reads an outer inode's data (file content or directory data). Fails unless the
	// declared size is read in full.
	bool ReadOuterData(const OuterInode& inode, std::vector<uint8_t>& out) {
		// inode.size is attacker-controlled: cap the allocation. Real directory
		// data is a fraction of a block; this only guards malformed packages.
		if (inode.size > MaxDirectoryDataSize) {
			return false;
		}
		out.assign(static_cast<size_t>(inode.size), 0);
		return inode.size == 0 ||
		       ReadOuterBlocksAt(inode.blocks, 0, inode.size, out.data()) == inode.size;
	}

	// Returns nullopt on a malformed record; all-zero padding/termination is valid.
	static std::optional<std::vector<DirItem>> ParseDirData(const std::vector<uint8_t>& data) {
		std::vector<DirItem> items;
		size_t               pos = 0;
		while (pos + 16 <= data.size()) {
			const auto inode      = Read32(data.data() + pos);
			const auto kind       = Read32(data.data() + pos + 4);
			const auto name_len   = Read32(data.data() + pos + 8);
			const auto entry_size = Read32(data.data() + pos + 12);
			// 64-bit comparisons: name_len/entry_size are attacker-controlled u32s and
			// must not wrap when added to each other or to pos.
			if (entry_size < 16 || name_len > entry_size - 16 ||
			    static_cast<uint64_t>(entry_size) > data.size() - pos) {
				// Directory data is padded with zero bytes; only all-zero tails are
				// valid termination, anything else is a malformed record.
				const auto tail_zero = std::all_of(
				    data.begin() + static_cast<std::ptrdiff_t>(pos), data.end(),
				    [](uint8_t b) { return b == 0; });
				return tail_zero ? std::optional<std::vector<DirItem>>(std::move(items))
				                 : std::nullopt;
			}
			if (kind == DirentFile || kind == DirentDir) {
				DirItem item;
				item.inode  = inode;
				item.is_dir = kind == DirentDir;
				item.name.assign(reinterpret_cast<const char*>(data.data() + pos + 16),
				                 name_len);
				items.push_back(std::move(item));
			}
			pos += entry_size;
		}
		const auto tail_zero = std::all_of(
		    data.begin() + static_cast<std::ptrdiff_t>(pos), data.end(),
		    [](uint8_t b) { return b == 0; });
		return tail_zero ? std::optional<std::vector<DirItem>>(std::move(items))
		                 : std::nullopt;
	}

	// inner PFS

	bool FindInnerMetadata(std::string* error) {
		// The inner superblock sits on a PFS block boundary after the file data.
		// Scan backwards in block-size windows for the version+magic signature.
		const auto per_block = PfsBlockSize / InodeSize;
		uint64_t   end       = m_inner_size; // exclusive end of the unscanned region
		uint64_t   scanned   = 0;
		std::vector<uint8_t> window;

		while (end > 0 && scanned < MaxScanBlocks) {
			const uint64_t chunk  = std::min<uint64_t>(8u << 20, end);
			const uint64_t start  = (end - chunk) & ~(PfsBlockSize - 1);
			const uint64_t length = end - start;
			if (window.size() < length) {
				window.resize(static_cast<size_t>(length));
			}
			if (ReadInnerAt(start, length, window.data()) != length) {
				SetError(error, "failed to read inner image while scanning for metadata");
				return false;
			}
			scanned += length / PfsBlockSize;

			if (end > 0xE0) {
				// Block-aligned candidates whose 0xE0-byte header fits [start, end).
				uint64_t cand = (end - 0xE0) & ~(PfsBlockSize - 1);
				for (; cand >= start;) {
					const auto* hdr = window.data() + (cand - start);
					if (Read64(hdr) == PfsVersion && Read64(hdr + 8) == PfsMagic &&
					    Read16(hdr + 0x1C) == PfsInnerMode &&
					    Read32(hdr + 0x20) == PfsBlockSize) {
						const auto inode_count  = Read64(hdr + 0x30);
						const auto table_blocks = Read64(hdr + 0x40);
						const auto table_block  = Read64(hdr + 0xD8);
						// Overflow-safe: the whole inode table must fit in the inner image.
						const auto image_blocks = m_inner_size / PfsBlockSize;
						const auto inodes_per_block = PfsBlockSize / InodeSize;
						if (inode_count > kRootInode && inode_count <= MaxInodeCount &&
						    table_blocks != 0 && table_block <= image_blocks &&
						    table_blocks <= image_blocks - table_block &&
						    inode_count <= table_blocks * inodes_per_block) {
							// Sanity: the root directory inode must be a directory whose
							// data extent lies inside the inner image; otherwise keep
							// scanning for an earlier usable superblock.
							const auto table_off = table_block * PfsBlockSize;
							const auto root_off =
							    table_off + (kRootInode % per_block) * InodeSize;
							uint8_t raw[InodeSize] {};
							if (ReadInnerAt(root_off, sizeof(raw), raw) &&
							    Read16(raw) == InodeDirMode &&
							    Read64(raw + 8) != 0 &&
							    Read64(raw + 8) <= MaxDirectoryDataSize &&
							    Read64(raw + 0x60) <= m_inner_size &&
							    Read64(raw + 8) <= m_inner_size - Read64(raw + 0x60)) {
								m_inner_header.inode_count  = inode_count;
								m_inner_header.total_blocks = Read64(hdr + 0x38);
								m_inner_header.table_blocks = table_blocks;
								m_inner_header.table_block  = table_block;
								return true;
							}
						}
					}
					if (cand == start) {
						break;
					}
					cand -= PfsBlockSize;
				}
			}
			end = start;
		}
		SetError(error, "inner PFS metadata not found");
		return false;
	}

	std::optional<InnerNode> ReadInnerNode(uint64_t index) {
		if (index >= m_inner_header.inode_count) {
			return std::nullopt;
		}
		const auto per_block = PfsBlockSize / InodeSize;
		const auto offset    = m_inner_header.table_block * PfsBlockSize +
		                    (index / per_block) * PfsBlockSize + (index % per_block) * InodeSize;
		uint8_t    raw[InodeSize] {};
		if (!ReadInnerAt(offset, sizeof(raw), raw)) {
			return std::nullopt;
		}
		InnerNode node;
		node.mode    = Read16(raw);
		node.size    = Read64(raw + 8);
		node.logical = Read64(raw + 0x60);
		// File/directory data must lie inside the inner image.
		if (node.logical > m_inner_size || node.size > m_inner_size - node.logical) {
			return std::nullopt;
		}
		return node;
	}

	const InnerNode* GetInnerNode(uint64_t inode) {
		auto it = m_nodes.find(inode);
		if (it != m_nodes.end()) {
			return &it->second;
		}
		auto node = ReadInnerNode(inode);
		if (!node) {
			return nullptr;
		}
		return &m_nodes.emplace(inode, *node).first->second;
	}

	const std::vector<DirItem>* GetDirItems(uint64_t inode) {
		auto it = m_dirs.find(inode);
		if (it != m_dirs.end()) {
			return &it->second;
		}
		const auto* node = GetInnerNode(inode);
		if (node == nullptr || node->mode != InodeDirMode || node->size == 0 ||
		    node->size > (64u << 20)) {
			return nullptr;
		}
		std::vector<uint8_t> data(static_cast<size_t>(node->size));
		if (ReadInnerAt(node->logical, node->size, data.data()) != node->size) {
			return nullptr;
		}
		auto items = ParseDirData(data);
		if (!items) {
			return nullptr;
		}
		return &m_dirs.emplace(inode, std::move(*items)).first->second;
	}

	File                  m_pkg;
	uint64_t              m_pfs_offset  = 0;
	uint64_t              m_pfs_size    = 0;
	uint64_t              m_pfs_blocks  = 0;
	uint64_t              m_inner_size  = 0;
	PfsHeader             m_outer_header;
	PfsHeader             m_inner_header;
	std::vector<uint32_t> m_inner_blocks;
	std::unordered_map<uint64_t, InnerNode>          m_nodes;
	std::unordered_map<uint64_t, std::vector<DirItem>> m_dirs;
	std::mutex                                        m_mutex;
};

} // namespace

std::shared_ptr<ArchiveReader> OpenPkgArchive(const std::filesystem::path& path,
                                              std::string* error) {
	return PkgArchiveReader::Open(path, error);
}

} // namespace Common
