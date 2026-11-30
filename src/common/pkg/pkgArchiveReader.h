#ifndef KYTY_COMMON_PKG_PKG_ARCHIVE_READER_H_
#define KYTY_COMMON_PKG_PKG_ARCHIVE_READER_H_

// Read-only ArchiveReader backend for a mounted PS5 package.
//
// The tree (see pkgNodeTree.h) holds two kinds of files: CNT metadata whose
// bytes are in memory, and inner-PFS files described by logical extents. Reads
// are positional and synchronous; no shared state is mutated, so any number of
// threads may read through one instance.
//
// Kraken decompression is not available in this tree yet. An extent that needs
// it returns the bytes completed before it and sets the ArchiveReader error
// state (HasError / LastError); EOF and short reads stay error-free.
//
// Adapted from SharpEmu src/SharpEmu.HLE/FileSystem/Pkg/Ps5PackageSource.cs
// (Read / LookUp) and Ps5InnerImage.cs (block walk, sparse blocks),
// GPL-2.0-only, Copyright (C) 2026 SharpEmu Emulator Project.
// Attribution preserved; all C++ is original to KytyPS5.

#include "common/archiveReader.h"
#include "common/common.h"
#include "common/file.h"
#include "common/pkg/packageSource.h"
#include "common/pkg/pkgNodeTree.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace Common::Pkg {

// A contiguous logical range of the inner image. Extents are sorted by logical
// offset and must not overlap; gaps in the logical address space read as zeros.
struct PfsExtent {
	uint64_t logical = 0;        // first logical byte in the inner image
	uint64_t size = 0;           // logical length (zero-size extents are ignored)
	uint64_t source = 0;         // package byte offset of the first stored byte
	uint64_t stored = 0;         // stored byte length; 0 means sparse (zeros)
	bool     needs_decode = false; // true: Kraken decode required, unsupported
};

class PkgArchiveReader final: public ArchiveReader {
public:
	PkgArchiveReader(PkgNodeTree tree, std::shared_ptr<PackageSource> source,
	                 std::vector<PfsExtent> extents);

	// PackageSource::Open returns a unique_ptr; accept it directly.
	PkgArchiveReader(PkgNodeTree tree, std::unique_ptr<PackageSource> source,
	                 std::vector<PfsExtent> extents)
	    : PkgArchiveReader(std::move(tree), std::shared_ptr<PackageSource>(std::move(source)),
	                       std::move(extents)) {}

	PkgArchiveReader(const PkgArchiveReader&) = delete;
	PkgArchiveReader& operator=(const PkgArchiveReader&) = delete;
	PkgArchiveReader(PkgArchiveReader&&) = delete;
	PkgArchiveReader& operator=(PkgArchiveReader&&) = delete;

	std::optional<Entry>        Find(std::string_view member) override;
	std::vector<File::DirEntry> List(std::string_view member) override;
	uint64_t                    Read(uint64_t id, uint64_t offset, uint32_t size, void* data) override;

	// Kraken extents set the base-class error (HasError/LastError) and return
	// the bytes completed before the unsupported block (0 if first). Callers
	// snapshot via ArchiveFile::HasError; EOF stays error-free with short reads.

private:
	// First extent whose logical start is strictly greater than `logical`.
	[[nodiscard]] size_t FirstExtentAfter(uint64_t logical) const;

	PkgNodeTree                    m_tree;
	std::shared_ptr<PackageSource> m_source;
	std::vector<PfsExtent>         m_extents;
};

} // namespace Common::Pkg

#endif /* KYTY_COMMON_PKG_PKG_ARCHIVE_READER_H_ */
