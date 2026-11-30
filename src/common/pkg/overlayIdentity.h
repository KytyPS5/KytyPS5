#ifndef KYTY_COMMON_PKG_OVERLAY_IDENTITY_H_
#define KYTY_COMMON_PKG_OVERLAY_IDENTITY_H_

// Identity, member routing and cache keys for a two-layer archive overlay
// (an immutable base plus an optional update). Paths are stored absolute so
// the identity does not depend on the process working directory.

#include "common/archive.h"
#include "common/file.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Common::Pkg {

// One on-disk archive participating in the overlay.
struct OverlayLayerIdentity {
	std::filesystem::path path        = {};      // absolute native host path
	uint64_t              length      = 0;       // host file size, bytes
	int64_t               mtime_ns    = 0;       // host last-write time, ns since Unix epoch
	uint64_t              fingerprint = 0;       // HashLayer(path, length, mtime_ns)

	[[nodiscard]] bool Valid() const noexcept { return !path.empty(); }
};

// Cache key for one block of one layer. The fingerprint namespaces blocks
// across overlay generations; index is the layer-local node/block index.
struct OverlayBlockKey {
	uint64_t archive_id = 0;
	uint64_t index      = 0;

	friend bool operator==(const OverlayBlockKey& lhs, const OverlayBlockKey& rhs) noexcept =
	    default;
};

// Stable identity of a mounted overlay. Use Make() so absolute paths, stat
// fields and the fingerprint are filled in consistently.
class OverlayIdentity {
public:
	static OverlayIdentity Make(const std::filesystem::path& base,
	                            const std::filesystem::path& update = {});

	OverlayIdentity() = default;

	[[nodiscard]] const OverlayLayerIdentity& Base() const noexcept { return m_base; }
	[[nodiscard]] const std::optional<OverlayLayerIdentity>& Update() const noexcept {
		return m_update;
	}

	// Combined fingerprint: changes when either layer's path, length or mtime changes.
	[[nodiscard]] uint64_t Fingerprint() const noexcept { return m_fingerprint; }
	// Hex form used to namespace caches on disk.
	[[nodiscard]] std::string ArchiveId() const;

	// Layers in routing priority order: update first (if present), then base.
	[[nodiscard]] std::vector<std::filesystem::path> LayerPaths() const;
	[[nodiscard]] std::optional<OverlayLayerIdentity> Layer(size_t index) const;
	[[nodiscard]] size_t LayerCount() const noexcept { return m_update ? 2u : 1u; }

	// Reuse the existing archive.ext!/member convention for virtual member paths.
	// Returns an empty path when layer_index is out of range.
	[[nodiscard]] std::filesystem::path MakeMemberPath(size_t              layer_index,
	                                                   std::string_view    member) const;

	// Cache keys mirror that convention: "<archiveId>!/<member>" for metadata and
	// {archive_id, index} for individual blocks.
	[[nodiscard]] std::string     CacheKey(std::string_view member) const;
	[[nodiscard]] OverlayBlockKey BlockKey(uint64_t index) const noexcept;

	// Deterministic FNV-1a over generic path bytes plus little-endian stat fields.
	static uint64_t HashLayer(const std::filesystem::path& path, uint64_t length,
	                          int64_t mtime_ns);

	// Virtual overlay member routing, reusing the `archive!/member` convention
	// with a synthetic `overlay::<hexFingerprint>` host. No physical merged
	// archive, manifest or temp directory is created.
	[[nodiscard]] std::filesystem::path ToOverlayPath() const;
	static bool IsOverlayPath(const std::filesystem::path& path);
	static uint64_t OverlayFingerprint(const std::filesystem::path& path);

	// Process-local overlay registry: fingerprint -> live overlay reader.
	// Rebuilt from CLI args on re-exec, so LoadExec re-execution reconstructs it.
	static void RegisterOverlay(uint64_t fingerprint,
	                            std::weak_ptr<Common::ArchiveReader> reader);
	static std::shared_ptr<Common::ArchiveReader> LookupOverlay(uint64_t fingerprint);

private:
	OverlayLayerIdentity              m_base;
	std::optional<OverlayLayerIdentity> m_update;
	uint64_t                          m_fingerprint = 0;
};

} // namespace Common::Pkg

namespace std {

template <>
struct hash<Common::Pkg::OverlayBlockKey> {
	size_t operator()(const Common::Pkg::OverlayBlockKey& key) const noexcept {
		size_t seed = std::hash<uint64_t> {}(key.archive_id);
		seed ^= std::hash<uint64_t> {}(key.index) + 0x9e3779b97f4a7c15ull + (seed << 6u) +
		        (seed >> 2u);
		return seed;
	}
};

} // namespace std

#endif /* KYTY_COMMON_PKG_OVERLAY_IDENTITY_H_ */
