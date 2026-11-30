#ifndef KYTY_COMMON_PKG_PKG_IMAGE_READER_H_
#define KYTY_COMMON_PKG_PKG_IMAGE_READER_H_

// Read-only ArchiveReader over one opened PS5 package, served from the inner
// image on demand (stored, sparse and Kraken blocks). CNT files are served from
// memory. This is the direct-mount backend (SharpEmu Ps5PackageSource
// semantics, GPL-2.0-only attribution).

#include "common/archiveReader.h"
#include "common/pkg/pkgBlockCache.h"
#include "common/pkg/pkgNodeTree.h"
#include "common/pkg/ps5Package.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace Common::Pkg {

class PkgImageReader final : public ArchiveReader {
public:
	// Takes ownership of an opened package and its already-loaded tree.
	// `tree` must have been built from package metadata + inner files with
	// CntFile entries carrying bytes and PfsFile entries carrying
	// (logical,size).
	//
	// Decoded blocks are stored in `blockCache`; when it is null the
	// process-wide PkgBlockCache::Shared() is used, so a base reader and an
	// update reader opened the default way share one 256 MiB budget. Tests may
	// pass an isolated cache.
	static std::shared_ptr<PkgImageReader> Open(
	    std::unique_ptr<Ps5Package>    package,
	    std::string*                   error      = nullptr,
	    std::shared_ptr<PkgBlockCache> blockCache = nullptr);

	~PkgImageReader() override;

	PkgImageReader(const PkgImageReader&)            = delete;
	PkgImageReader& operator=(const PkgImageReader&) = delete;

	std::optional<Entry>        Find(std::string_view member) override;
	std::vector<File::DirEntry> List(std::string_view member) override;
	uint64_t                    Read(uint64_t id, uint64_t offset, uint32_t size,
	                                 void* data) override;

	[[nodiscard]] const std::string& ContentId() const;

	// Archive-format entry point used by Common::OpenArchive for ".pkg".
	// Returns nullptr when the file is not a supported PS5 package (including
	// PS4 packages, which are refused for direct mount).
	static std::shared_ptr<ArchiveReader> OpenArchivePath(const std::filesystem::path& path);

private:
	PkgImageReader(std::unique_ptr<Ps5Package> package, PkgNodeTree tree,
	               Ps5Package::Tree loaded, std::shared_ptr<PkgBlockCache> blockCache,
	               uint64_t packageId);

	struct ReaderStats {
		std::atomic<uint64_t> hits {0};
		std::atomic<uint64_t> misses {0};
		std::atomic<uint64_t> decodes {0};
		std::atomic<uint64_t> coalesced {0};
		std::atomic<uint64_t> bytesDecoded {0};
		std::atomic<uint64_t> readAhead {0};
	};
	std::unique_ptr<Ps5Package> m_package;
	PkgNodeTree                 m_tree;
	Ps5InnerImage*              m_image = nullptr;

	// Shared decoded-block substrate; keys are namespaced by m_packageId so a
	// base and an update package never alias the same block index.
	std::shared_ptr<PkgBlockCache> m_blockCache;
	uint64_t                       m_packageId       = 0;
	uint64_t                       m_evictionsAtOpen = 0;
	ReaderStats                    m_stats;

	// Read-ahead bookkeeping: the last end offset served per archive member.
	std::mutex                            m_readAheadMutex;
	std::unordered_map<uint64_t, uint64_t> m_cursors;

	std::shared_ptr<const std::vector<uint8_t>> GetBlock(size_t index, bool readAhead = false);
	void                                        Prefetch(size_t index);
	void                                        PrintStats() const;
};

} // namespace Common::Pkg

#endif /* KYTY_COMMON_PKG_PKG_IMAGE_READER_H_ */
