#ifndef KYTY_COMMON_PKG_OVERLAY_ARCHIVE_READER_H_
#define KYTY_COMMON_PKG_OVERLAY_ARCHIVE_READER_H_

// Ordered, read-only archive overlay. Layers are probed highest priority first
// (update, then base). Find/Read resolve to the single winning layer: a read is
// never retried against the base. List is the deduplicated union of all layers.

#include "common/archiveReader.h"
#include "common/common.h"
#include "common/file.h"
#include "common/pkg/overlayIdentity.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Common::Pkg {

class OverlayArchiveReader final : public Common::ArchiveReader {
public:
	// Opens each layer via Common::OpenArchive, in priority order. Fails if any
	// layer cannot be opened. Prefer FromReaders when readers are already shared.
	static std::shared_ptr<OverlayArchiveReader> Open(const OverlayIdentity& identity,
	                                                  std::string*           error = nullptr);

	// Adopts already-open readers as the ordered layers. Ownership is shared so
	// the underlying reader cache entries stay alive for the overlay's lifetime.
	static std::shared_ptr<OverlayArchiveReader> FromReaders(
	    OverlayIdentity identity, std::vector<std::shared_ptr<Common::ArchiveReader>> layers);

	~OverlayArchiveReader() override = default;

	KYTY_CLASS_NO_COPY(OverlayArchiveReader);

	std::optional<Entry>        Find(std::string_view member) override;
	std::vector<File::DirEntry> List(std::string_view member) override;
	uint64_t                    Read(uint64_t id, uint64_t offset, uint32_t size,
	                                 void* data) override;

	[[nodiscard]] const OverlayIdentity& Identity() const noexcept { return m_identity; }
	// Translates an Entry::id into {archiveId, index} for the block cache.
	[[nodiscard]] OverlayBlockKey BlockKey(uint64_t id) const;

private:
	struct Layer {
		std::shared_ptr<Common::ArchiveReader> reader;
		uint64_t                               archive_id = 0;
	};

	struct ResolvedEntry {
		size_t   layer   = 0;
		uint64_t node    = 0;
		uint64_t size    = 0;
		bool     is_file = false;
	};

	explicit OverlayArchiveReader(OverlayIdentity identity)
	    : m_identity(std::move(identity)) {}

	std::optional<ResolvedEntry> Resolve(uint64_t id) const;

	OverlayIdentity            m_identity;
	std::vector<Layer>         m_layers; // priority order: update, base
	mutable std::mutex         m_mutex;
	mutable std::vector<ResolvedEntry> m_resolved; // Entry::id == index
};

} // namespace Common::Pkg

#endif /* KYTY_COMMON_PKG_OVERLAY_ARCHIVE_READER_H_ */
